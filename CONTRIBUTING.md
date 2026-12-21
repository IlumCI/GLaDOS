# Contributing to GLaDOS

Read [`CLAUDE.md`](CLAUDE.md) first if you are going to touch the kernel: it is
the long version of this file, and the conventions here are unusual on purpose.
The short version is that comments carry the *why*, measurements carry their
method, and a negative result stays in the tree.

## Licence and sign-off

Source code contributions are accepted under the **Mozilla Public License 2.0**,
the same licence as the project (see [`LICENSE`](LICENSE) and the Copyright
section of [`README.md`](README.md)). You keep the copyright in your work; the
licence is what the project and everybody else gets.

Every commit must be signed off:

```bash
git commit -s
```

That adds a line like `Signed-off-by: Your Name <you@example.com>` and asserts
the Developer Certificate of Origin below. There is no CLA and nothing to email.

### Developer Certificate of Origin 1.1

By making a contribution to this project, I certify that:

(a) The contribution was created in whole or in part by me and I have the right
to submit it under the open source license indicated in the file; or

(b) The contribution is based upon previous work that, to the best of my
knowledge, is covered under an appropriate open source license and I have the
right under that license to submit that work with modifications, whether
created in whole or in part by me, under the same open source license (unless I
am permitted to submit under a different license), as indicated in the file; or

(c) The contribution was provided directly to me by some other person who
certified (a), (b) or (c) and I have not modified it.

(d) I understand and agree that this project and the contribution are public
and that a record of the contribution (including all personal information I
submit with it, including my sign-off) is maintained indefinitely and may be
redistributed consistent with this project or the open source license(s)
involved.

## What the licence covers

The MPL-2.0 covers the source code. The prose in `docs/` and `design/`, the
images, and the GLaDOS name and marks are not covered by it and remain all
rights reserved -- so a documentation change is welcome as a pull request, but
it is not licensed the way a code change is. Third-party material keeps its own
licence, listed in [`NOTICE.md`](NOTICE.md).

## Building and testing

There is no `cargo test`: this is a `no_std` UEFI binary with no host test
runner. The checks are the boot selftests and driving QEMU:

```bash
cargo build --release
python3 tools/drive.py --no-payload --qemu-extra "-accel kvm -cpu host" "diag all"
```

`drive.py` prefers the release artifact, so build before driving. Say what you
measured and how in the pull request; a figure with no method is the thing this
tree refuses.

## Pull requests

- One change, with the reason in the description.
- If it moves a number, show the before and after and the command that produced
  them.
- If it fixes a bug, a test that would have caught it is worth more than the
  fix.
- No new dependency without going through the policy at the top of
  [`Cargo.toml`](Cargo.toml): vendored, audited, credited. GPL-licensed code is
  not accepted into the kernel.

## Reporting

Bugs and questions go to the repository's issue tracker. Security problems
should not be filed in public; reach the maintainer first.
