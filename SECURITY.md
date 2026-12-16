# Security Policy

## Supported Versions

| Version | Supported |
|---|---|
| `0.1.x` | Yes |

## Reporting a Vulnerability

Please do **not** open a public GitHub issue for security vulnerabilities (for example, unsafe
deserialization, command injection in media paths, or malicious checkpoint/adapter loading).

Instead, report vulnerabilities privately via GitHub Security Advisories on the
`latrixlabs/obs-splat` repository with:

- A description of the issue and affected component/version.
- Minimal reproduction steps or proof-of-concept input.
- Any suggested mitigation or patch.

We aim to acknowledge reports within 72 hours and coordinate a fix before public disclosure.

## Security Design Notes

- Inference weights (`obssplat.safetensors`) and LoRA adapters (`.lora.safetensors`) use
  `safetensors` exclusively — never `pickle` / `torch.load`.
- Training checkpoints (`checkpoints/latest.pt`) store optimizer and RNG state via `torch.save` for
  local resume only; only resume checkpoints you created or trust.
- External `ffmpeg` / `ffprobe` invocations pass argument lists directly (`shell=False`).
