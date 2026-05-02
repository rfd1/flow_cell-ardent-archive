# WSL Container Memory Notes

## Why this note exists

On 2026-04-03, the manufactured Gate 3b dense `k=3` pilot

```bash
python scripts/run_memo_manufactured_convergence.py --kind frozen --ks 3 \
  --solver-policy auto --linear-backend dense
```

was killed after about `24m56s` under the current container limit. This is a
`resource-limit failure` rather than evidence that the regularization policy is
mathematically invalid.

At the time of the run, `free -h` inside the container showed about `7.7 GiB`
total memory, which is too tight for the dense manuscript-window sweep.

## Recommended WSL change

Create or edit this file on Windows:

`C:\Users\<your-user>\.wslconfig`

Suggested contents:

```ini
[wsl2]
memory=16GB
swap=8GB
processors=8
```

If the host machine has enough RAM available, `20GB` or `24GB` is even safer
for the dense `k=3` manufactured runs.

## Apply the change

From PowerShell:

```powershell
wsl --shutdown
```

If Docker Desktop is in use:

1. Quit Docker Desktop.
2. Run `wsl --shutdown`.
3. Start Docker Desktop again.
4. Reopen the repository in the devcontainer.
5. Rebuild the container if needed.

## Verify after rebuild

Inside the rebuilt container, run:

```bash
free -h
```

The `Mem:` total should reflect the new WSL allocation rather than the old
`7.7GiB` limit.

## If memory still looks capped

If the rebuilt container still reports about `7.7 GiB`, add an explicit
container memory limit in [.devcontainer/docker-compose.yml](/workspace-flowcell/.devcontainer/docker-compose.yml):

```yaml
services:
  app:
    mem_limit: 16g
    memswap_limit: 24g
    shm_size: "1g"
```

Then rebuild the devcontainer again.

## Next step after rebuild

Re-check:

```bash
free -h
```

If the container sees the larger memory budget, resume Gate 3b manufactured
policy runs.
