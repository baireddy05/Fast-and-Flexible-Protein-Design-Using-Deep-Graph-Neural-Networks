# Host Fast and Flexible Protein Design Using Deep Graph Neural Networks on Oracle Cloud

This release runs the same FastAPI application, CPU model, reference structures and browser pages as the laptop demo. Caddy serves the public address. The model runs in a separate container on the same VM. Requests to upload a structure go to that VM.

## Pick the free instance

Use an available **VM.Standard.A1.Flex** in the tenancy's **home region**. A starting allocation for this single-user demo is **1 OCPU, 6 GB RAM and a 50 GB boot volume**, provided the tenancy has that much free allowance left. Select an eligible Ubuntu 24.04 Arm image and check the console's cost estimate and existing allocation before creating the VM. Oracle may run out of A1 capacity in an availability domain. [Oracle Always Free resources](https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm)

Use a public subnet with an internet gateway, a default route to that gateway and a public IP. Allow inbound TCP 80 and 443 for visitors in the instance's network security group or subnet security list. Restrict SSH port 22 to the administrator's IP. Check the guest firewall as well. The model's internal port 8000 stays inside the container network.

## Install the release

The Hyderabad deployment uses the second Always Free option, **VM.Standard.E2.1.Micro**, because the A1 shape was out of capacity. It runs Ubuntu 24.04 Minimal for AMD64 with 1 GB of RAM, one application worker and 2 GiB of swap on its existing boot disk. Oracle may reclaim idle free instances. Keep the local release for the presentation.

The Windows packaging command below creates the release and its SHA-256 checksum in `tmp`. Transfer both files to the Ubuntu user's home directory using the VM’s SSH connection.

```powershell
.\venv311\Scripts\python.exe deploy/oracle/package.py
scp -i "PATH_TO_PRIVATE_KEY" tmp/structure-studio-oracle.tar.gz tmp/structure-studio-oracle.tar.gz.sha256 ubuntu@VM_PUBLIC_IP:~/
```

Run these commands on the Ubuntu VM.

```sh
cd ~
sha256sum --check structure-studio-oracle.tar.gz.sha256 || exit 1
mkdir -p ~/structure-studio
cd ~/structure-studio
tar -xzf ~/structure-studio-oracle.tar.gz
sh start.sh
python3 check_site.py http://127.0.0.1
```

A successful health response includes `"status":"ok"` and `"model":"ProteinSolver"`. Open `http://VM_PUBLIC_IP/` from another device to test the public route with the bundled example. This first IP-based check uses plain HTTP.

## Share the HTTPS website

For a public IPv4 address, Caddy can obtain and renew a trusted short-lived certificate directly from Let's Encrypt. For the IP deployment, add these two lines to the release directory's `.env`, substituting the VM's assigned address.

```dotenv
STUDIO_PUBLIC_IP=129.225.98.253
COMPOSE_FILE=compose.yaml:compose.ip.yaml
```

Run `sudo docker compose up -d --wait`. On another computer, run `python deploy/oracle/check_site.py https://129.225.98.253` using the same address. Keep Caddy's data volume across restarts so it can renew its certificate. [Let's Encrypt IP certificates](https://letsencrypt.org/2026/01/15/6day-and-ip-general-availability)

### Using your own hostname instead

The deployed site serves both [proteinsolver.duckdns.org](https://proteinsolver.duckdns.org/) and the IP address. In IP mode, Caddy loads additional names from `sites/*.caddy`. The release includes `sites/proteinsolver.caddy` for the registered Duck DNS name. On a different server, use a hostname you control and point its DNS record to that server before starting Caddy. For a hostname-only installation, use the base Compose file and the instructions below.

Point the DNS A record of a hostname you control to the VM's public IPv4 address. In the release directory set `SITE_ADDRESS` in the Compose `.env` file to that hostname. For example, use `SITE_ADDRESS=studio.example.org` with your own domain substituted. Run `sudo docker compose up -d` again. With DNS and ports 80/443 reachable, Caddy obtains and renews the HTTPS certificate. [Caddy automatic HTTPS](https://caddyserver.com/docs/automatic-https)

From a second device, open the HTTPS address, select **Load ubiquitin demo**, and generate one candidate with all positions blank. Expect **20 of 76** matches for 1UBI. In **Evidence**, confirm the folding table loads. If the local health check succeeds but a visitor cannot connect, check the public IP, OCI ingress and the guest firewall. For application or certificate errors use `sudo docker compose logs --tail=100 studio web`.

The same end-to-end check can run from the presentation laptop using the public URL. Substitute the assigned address for the example below.

```powershell
.\venv311\Scripts\python.exe deploy/oracle/check_site.py https://studio.example.org
```
