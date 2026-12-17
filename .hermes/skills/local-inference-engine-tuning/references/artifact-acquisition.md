# Getting and validating a large model pack (HF downloads, conversions)

Applies whenever the plan needs a 20-50 GB artifact that did not come with the install: a
new quant, a community conversion, or a pack you build yourself.

## 1. Download with verification, not with speed

`aria2c -x8 -s8` against the Hub is fast and **silently corrupts** big files: it exits with
code 7 or 22 (HTTP errors from too many parallel connections), leaves the file at its exact
nominal size, and the unwritten segments read as zeros. Nothing in the exit status says so.

The failure surfaces much later, inside the engine, as
`'utf-32-be' codec can't decode byte 0x00 in position N: truncated data` — which reads like a
broken pack and sends you off inventing converter bugs.

Rules:

- Download with `hf download <repo> --local-dir DIR`: it validates each file against the Hub
  hash and resumes. Slower (~8 MB/s here) but correct; budget the wait.
- If a mirror or aria2 is unavoidable, keep it to `-x2 -s2 -m10 --retry-wait 5` and verify.
- **Always verify before testing**: `GET https://huggingface.co/api/models/<repo>?blobs=true`,
  read `siblings[].lfs.sha256`, and compare with your own `sha256sum`. Do this for the artifact
  *and* for every companion file (n-gram table, mmproj) — one corrupt companion poisons a
  conversion that otherwise parses fine.
- **One writer per file**: a killed ssh leaves its `curl`/`wget` child running. Relaunching onto the same path puts two writers on one file — the size comes out right and the sha256 does not. Kill old writers first (`pkill -x curl`, never `pkill -f` over ssh), delete the partial, download with a single process, and verify against the Hub `lfs.sha256`.
- `hf download --include` is ignored when you also list filenames explicitly (it warns
  `Ignoring --include since filenames have been explicitly set`), so it fetches the wrong set
  and looks like a slow download. Download named files one by one instead.

## 2. Look for an existing pack before writing converter code

Community conversions appear within days: search the Hub (`?search=<model> basalt`, and the
model author's profile) for the exact quant you want before patching a converter. A pack built
by someone else with a verified hash removes an entire day of work — and the official vendor
packs are usually the only ones with the drafter and expert profile the engine expects.

This is not hypothetical: a per-tensor pack that our own conversion could not run (the
`attn_k` type below) already existed as a community `.basalt`, hash-verified, and it loaded
first try at the same speed and quality. Check the Hub **before** opening the converter — and
when both exist, prefer the community pack and keep your own conversion as the fallback, not
the other way round. Vendor repos are worth re-checking on the day you need them: the same
repo added a second format (NVFP4) overnight while this work was in progress.

Verify the route with the checklist that matters: hash matches → loads → `placed`/`resident`
line is healthy → same speed on your prompt set → one image with a numeric assertion. A pack
that satisfies all five is a promotion candidate regardless of who built it.

## 3. When converting a foreign GGUF, compare tensor types against a pack that works

Converting is cheap (tens of seconds to a few minutes for 30-40 GiB); the trap is the quant
scheme. A converted pack can load its weights and still die at the engine's capture stage:

```
verify: blk.3.attn_k.weight is not served natively
```

That means a tensor sits in a GGML type the kernels do not implement for that op. Diagnose by
comparing histograms, not by guessing:

```python
from gguf import GGUFReader            # pip install gguf (pure python)
reader = GGUFReader(path)
import collections
print(collections.Counter(t.tensor_type.name for t in reader.tensors))
```

Per-tensor mixed-precision packs (e.g. scheme-search quants) keep attention projections at
BF16 for accuracy, while the pack the engine was built around stores them as Q8_0. The fix is
a requantization step in the converter, not a runtime flag: `--spec 0`, `--no-capture`,
`--no-pool` and `--expert-profile-save` all still fail on the same tensor.

If the engine complains about a missing expert profile for a converted pack, its own CLI
can bootstrap one: `--expert-profile-save <path>` (then `--expert-profile <path>` on later
loads).

## 4. Report the pack, not just the numbers

When a pack fails, state which of the three layers failed — download integrity, conversion,
or kernel coverage — with the exact message. The three are fixed in completely different
places, and conflating them burns the user's trust in every measurement that follows.

## 5. Hardware-locked formats: check the runtime before downloading

A new quant format on the Hub can be completely unusable here. Before pulling tens of GB,
read the model card for the **required runtime** and hardware: e.g. `HINT4L` / `HINT8` packs
(OpensourceWTF) are 4-bit/8-bit lookup-table formats whose kernels (`TurboNAX`, Zig) only run
on the neural accelerators (NAX) of Apple M5 GPUs, served by `mlx-serve` + a CommunityServe
plugin; they are text-only and there is no GGUF/CUDA conversion (search the Hub for `<name>
gguf` to confirm). The same rule kills packs that need a specific engine fork or a different
GPU family: confirm engine + hardware + input modalities from the card first; if it is locked
to another platform, say so and stop — do not download.
