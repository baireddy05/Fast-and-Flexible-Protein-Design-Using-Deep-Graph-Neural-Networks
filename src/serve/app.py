"""Local ProteinSolver research workspace backed by the published network."""
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

import torch
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from src.eval.eval_paper_reference import PAPER_AA, PAPER_MASK
from src.generate.score import score_sequence
from src.serve.pretrained import ROOT, REFERENCES, WEIGHTS_SHA, ModelUnavailable, load_reference, predict_reference
from src.serve.structure_files import MAX_BYTES, design_structure, inspect_structure

RAW_DIR = os.environ.get("PS_RAWDIR", str(ROOT / "data/raw"))
torch.set_num_threads(max(1, int(os.environ.get("PS_CPU_THREADS", "2"))))
app = FastAPI(title="Fast and Flexible Protein Design Using Deep Graph Neural Networks")
FRONTEND_DIR = Path(__file__).with_name("frontend")
app.mount("/workspace", StaticFiles(directory=FRONTEND_DIR), name="workspace")


@app.get("/", include_in_schema=False)
def workspace():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/health")
def health():
    try:
        load_reference()
    except ModelUnavailable:
        return JSONResponse({"status": "unavailable", "pretrained_examples_ready": False}, status_code=503)
    return {"status": "ok", "device": "cpu", "model": "ProteinSolver",
            "source_sha256": WEIGHTS_SHA, "pretrained_examples_ready": True}


@app.exception_handler(ModelUnavailable)
async def unavailable(request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=503)


@app.get("/pretrained/{pdb}")
def pretrained_example(pdb: str, positions: Optional[str] = None, count: int = Query(1, ge=1, le=5)):
    pdb = pdb.lower()
    if pdb not in REFERENCES:
        raise HTTPException(404, "Choose a reference structure from the workspace.")
    try:
        return predict_reference(pdb, positions, count)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


async def coordinate_text(request):
    data = bytearray()
    async for part in request.stream():
        if len(data) + len(part) > MAX_BYTES:
            raise HTTPException(413, "Choose a coordinate file of 10 MiB or smaller.")
        data.extend(part)
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(400, "Choose a plain text PDB or mmCIF file.") from exc


@app.post("/structure/inspect")
async def inspect_file(request: Request, chain: Optional[str] = None):
    try:
        return await run_in_threadpool(inspect_structure, await coordinate_text(request), chain, RAW_DIR)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/structure/design")
async def design_file(request: Request, chain: Optional[str] = None, positions: Optional[str] = None,
                      count: int = Query(1, ge=1, le=5), model: Literal["pretrained"] = "pretrained"):
    try:
        return await run_in_threadpool(design_structure, await coordinate_text(request), chain, RAW_DIR, positions, count)
    except FileNotFoundError as exc:
        raise HTTPException(503, f"The selected {model} checkpoint or demo inputs are unavailable.") from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


def reference_inputs(pdb):
    code = pdb.lower()
    if code not in REFERENCES:
        raise HTTPException(404, "Choose a reference structure from the workspace.")
    model, graphs = load_reference()
    return model, graphs[code]


def sequence_score(model, graph, sequence):
    labels = torch.tensor([PAPER_AA.index(letter) for letter in sequence])
    return score_sequence(model, labels, graph["edges"], graph["features"], "cpu")


@lru_cache(maxsize=len(REFERENCES))
def native_score(code):
    model, graph = reference_inputs(code)
    return sequence_score(model, graph, graph["sequence"])


@app.get("/wt")
def wt(pdb: str = "1ubq"):
    _, graph = reference_inputs(pdb)
    sequence = graph["sequence"]
    return {"pdb": pdb.lower(), "len": len(sequence), "seq": sequence,
            "score": native_score(pdb.lower()), "model": "pretrained"}


class ScoreReq(BaseModel):
    pdb: str = "1ubq"
    seq: str = Field(max_length=256)


@app.post("/score")
def score(req: ScoreReq):
    model, graph = reference_inputs(req.pdb)
    native = graph["sequence"]
    sequence = req.seq.strip().upper()
    if len(sequence) != len(native) or any(a not in PAPER_AA for a in sequence):
        raise HTTPException(400, f"Enter {len(native)} standard amino acids.")
    value = native_score(req.pdb.lower()) if sequence == native else sequence_score(model, graph, sequence)
    return {"pdb": req.pdb.lower(), "model": "pretrained", "score": value,
            "id_to_wt": 100 * sum(a == b for a, b in zip(sequence, native)) / len(native)}


class MutReq(BaseModel):
    pdb: str = "1ubq"
    muts: list[str] = Field(min_length=1, max_length=20)
    mode: Literal["site", "full"] = "site"


@app.post("/mutate")
def mutate(req: MutReq):
    model, graph = reference_inputs(req.pdb)
    native = graph["sequence"]
    baseline = native_score(req.pdb.lower())
    differences = {}
    for mutation in req.muts:
        match = re.fullmatch(r"([A-Z])([1-9][0-9]{0,2})([A-Z])", mutation)
        if not match:
            raise HTTPException(400, "Use a substitution such as M1A.")
        before, number, after = match.groups()
        i = int(number) - 1
        if i >= len(native) or native[i] != before or after not in PAPER_AA:
            raise HTTPException(400, "The substitution must match the reference residue and position.")
        if req.mode == "full":
            differences[mutation] = sequence_score(model, graph, native[:i] + after + native[i+1:]) - baseline
        else:
            labels = torch.tensor([PAPER_AA.index(a) for a in native])
            labels[i] = PAPER_MASK
            with torch.inference_mode():
                logits = model(labels, graph["edges"], graph["features"])[i]
            differences[mutation] = float(logits[PAPER_AA.index(after)] - logits[PAPER_AA.index(before)])
    return {"pdb": req.pdb.lower(), "model": "pretrained", "wt_score": baseline,
            "mode": req.mode, "dscores": differences}


class GenReq(BaseModel):
    pdb: str = "1ubq"
    mode: Literal["oneshot", "pretrained"] = "oneshot"
    num: int = Field(default=1, ge=1, le=5)
    positions: Optional[str] = None


@app.post("/generate")
def generate(req: GenReq):
    return pretrained_example(req.pdb, req.positions, req.num)
