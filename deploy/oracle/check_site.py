"""Check a running Fast and Flexible Protein Design Using Deep Graph Neural Networks website with its public ubiquitin example."""
import argparse
import json
from urllib.request import Request, urlopen


def check_site(address):
    def read(path, body=None):
        request = Request(address.rstrip("/") + path, data=body)
        if body is not None:
            request.add_header("Content-Type", "application/octet-stream")
        with urlopen(request, timeout=90) as response:
            return response.read()

    health = json.loads(read("/health"))
    if health.get("status") != "ok" or health.get("model") != "ProteinSolver":
        raise ValueError("The published model is unavailable.")
    print("Model online.")

    for page, title in (("/", b"Design studio"), ("/workspace/reference.html", b"Reference lab"),
                        ("/workspace/evidence.html", b"Model evidence")):
        if title not in read(page):
            raise ValueError(f"Unexpected page at {page}")
    report = json.loads(read("/workspace/assets/validation/1ubq/report.json"))
    if report["design_weights_sha256"] != health["source_sha256"] or len(report["results"]) != 6:
        raise ValueError("Saved folding evidence differs from the expected demo.")
    print("Three pages and six saved folding measurements available.")

    sample = read("/workspace/assets/1ubi.pdb")
    inspected = json.loads(read("/structure/inspect", sample))
    if inspected["reference"] != "1ubi" or len(inspected["sequence"]) != 76:
        raise ValueError("The bundled upload did not match the expected chain.")
    run = json.loads(read("/structure/design?chain=A&count=1", sample))
    candidate = run["designs"][0]["seq"]
    matches = sum(a == b for a, b in zip(inspected["sequence"], candidate, strict=True))
    if matches != 20 or run["contact_pairs"] != 1419:
        raise ValueError(f"Unexpected ubiquitin result: {matches}/76 and {run['contact_pairs']} contacts")
    print("Upload and live inference passed: 20/76 matches and 1,419 contacts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="Website address, including http:// or https://")
    check_site(parser.parse_args().url)
