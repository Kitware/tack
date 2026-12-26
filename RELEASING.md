# Releasing Tack

`tack-core`, `tack-dataset` and `tack-rendering` are published to PyPI, at
one version, by `.github/workflows/publish.yml`.

## Once: PyPI, TestPyPI and GitHub

1. **PyPI and TestPyPI.** On each, add a trusted publisher for each project,
   `tack-core`, `tack-dataset` and `tack-rendering` (a "pending publisher"
   before the first upload; tack-rendering's first is 0.9.0):
   - owner `Kitware`, repository `tack`;
   - workflow `publish.yml`;
   - environment `pypi` on PyPI, `testpypi` on TestPyPI.

   **On each index, the projects' publishers must be identical in every
   field, the environment included.** A run logs in once, and the index
   matches it to *one* publisher, preferring one that names an environment;
   the token covers only that publisher's projects. With publishers that
   differ, the upload of the other project is refused:
   `403 Invalid API Token: OIDC scoped token is not valid for project
   'tack-core'` (0.8.0's dry run). A new project's pending publisher must
   name it exactly, or its first upload is refused: `400 Non-user identities
   cannot create new projects`. Its first upload turns it into an ordinary
   publisher.
2. **GitHub.** In the repository's settings, under Environments, add `pypi`
   and `testpypi`. Give `pypi` required reviewers, so a tag cannot publish
   without an approval.

No API token is stored anywhere: the upload authenticates with GitHub's OIDC
token.

## Each release

1. **Versions.**
   - Set `version` in `packages/tack-core/pyproject.toml`,
     `packages/tack-dataset/pyproject.toml` and
     `packages/tack-rendering/pyproject.toml` (say `0.8.0`), and in
     `CITATION.cff` with its `date-released`.
   - Update the release named in `docs/reference/language-contract.md`'s
     opening paragraph ("updated for the X.Y.0 release on <date>").
   - Raise tack-dataset's `tack-core[cpu]>=` requirement and tack-rendering's
     `tack-dataset>=` to the new version, so neither pairs with an older
     package from PyPI. The workflow refuses a build whose versions or
     requirements disagree, or whose tack-core requirement leaves out `[cpu]`
     (#538).
2. **The CHANGELOG.** Run `python tools/changelog.py release 0.8.0 YYYY-MM-DD`,
   and write the release's summary in `CHANGELOG.md`.
3. **Merge** those changes to `main`, through a pull request as usual.
4. **The dry run.** Run Actions > Publish > Run workflow on `main`. It builds
   and checks the three packages, then uploads them to TestPyPI. Then install
   them in clean environments, tack-core alone and all three:

   ```bash
   python -m venv /tmp/t && /tmp/t/bin/pip install \
     --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ \
     'tack-core[cpu]==0.8.0'
   cd /tmp && /tmp/t/bin/python /path/to/tack/tools/check_core_install.py
   /tmp/t/bin/pip install \
     --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ \
     'tack-dataset==0.8.0' 'tack-rendering==0.8.0'
   /tmp/t/bin/python -c "import tack.dataset as td, tack.expr, tack.rendering; print(td.wavelet(4))"
   ```

   TestPyPI keeps a version once uploaded, and the dry run skips files it
   already has, so a run that stopped part way (a project's pending publisher
   missing, say) can simply run again. To test changed packages again, upload
   a dev version (`0.8.0.dev1`) from a branch. A project's first upload, on
   TestPyPI and on PyPI, needs its pending publisher to name it exactly.
5. **Tag and push.** Push `v0.8.0` on the merge commit. The workflow checks
   that the tag is the packages' version, builds and checks again, and waits
   for the `pypi` environment's approval. Approve, and it publishes.
6. **The GitHub Release.** Publish a release from the tag, titled
   `Tack 0.8.0`, its notes the version's section of `CHANGELOG.md` (the
   summary and the entries, without the heading):

   ```bash
   python3 - > /tmp/notes.md <<'EOF'
   s = open("CHANGELOG.md").read()
   start = s.index("\n", s.index("## 0.8.0 ")) + 1
   print(s[start:s.index("\n## ", start)].strip())
   EOF
   gh release create v0.8.0 --verify-tag --title "Tack 0.8.0" --notes-file /tmp/notes.md
   ```

   Publishing it runs `.github/workflows/docs-versions.yml`, which builds the
   tag's documentation as `0.8` on GitHub Pages and makes it `latest`, the
   site's default; the tag alone builds no documentation. GitHub limits the
   notes to 125,000 characters.
7. **Check PyPI.**
   - Run `pip install 'tack-core[cpu]'` in a clean environment, then
     `pip install tack-dataset`; in another, `pip install tack-dataset`
     alone, which brings tack-core with its CPU backend; and in a third,
     `pip install tack-rendering` alone, which brings both.
   - The GPU extras are checked on the GPU machines (`[cuda]` on jura, `[hip]`
     on illyad, `[level_zero]` on headroom). A GPU extra brings no llvmlite,
     so with tack-core alone install it beside `cpu` (`'tack-core[cpu,cuda]'`)
     for anything that uses the CPU device; tack-dataset brings `cpu` itself.
   - For a minute or so after the upload, an installer may not see the new
     version yet ("unsatisfiable" from uv): wait and try again.

## Snapshots

To let someone try a feature before it is released, build a snapshot:
Actions > Snapshot > Run workflow (`.github/workflows/snapshot.yml`), or

```bash
gh workflow run snapshot.yml -R Kitware/tack -f source=584              # a pull request
gh workflow run snapshot.yml -R Kitware/tack -f source=main             # a branch, tag or commit here
gh workflow run snapshot.yml -R Kitware/tack -f source=owner/repo:branch -f name=octree-demo
```

It gives every package one development version (`0.9.0.dev202612111356`
after 0.8.0: the next minor and the time of the build), pins the packages'
requirements on each other to it, builds and checks the wheels as the
publish workflow does, and attaches them to a GitHub pre-release tagged
`snapshot-<name>` (`pr-584` by default for a pull request, else the
branch). The release's notes give the `pip install` command, by URL; no
GitHub login is needed, and nothing goes to PyPI. `tack.__version__` names the
version and the tag the commit. Running it again under a name replaces that
snapshot. Delete a snapshot once its work has merged:

```bash
gh release delete snapshot-<name> --cleanup-tag --yes -R Kitware/tack
```
