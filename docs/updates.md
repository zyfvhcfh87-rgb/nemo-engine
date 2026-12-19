# Updating NemoEngine.app

The app can check GitHub for a newer version and update itself **from the source checkout it was built from**
(v1 has no prebuilt releases; the release-bundle install path is designed in [design-gui-app.md](design-gui-app.md) §11 but not implemented).

- **How it is found.** `scripts/build_gui.sh` writes the version (`VERSION`), the commit (`git rev-parse --short
  HEAD`, plus `-dirty` if the tree had changes) and the checkout's absolute path (`NemoSourceRoot`) into the app's
  `Info.plist`. The Dashboard's **Updates** rows and the menu show them; a *dev build* badge marks builds that
  follow `main`, were built from a modified tree, or carry no release version.
- **Check.** **NemoEngine ▸ Check for Updates…** (⌘U, when the window is open), the menu-bar popover, or the
  Dashboard button. Channel `main` (the v1 default) asks `api.github.com` for the newest commit on `main` and
  compares it with the embedded commit (plus GitHub's compare API for "N commits behind" and the commit titles).
  Channel `releases` asks for the latest release and compares versions; until releases exist it says so.
  Automatic checks (**Settings ▸ Updates**: off / on launch (default) / daily) run in the background after
  startup, are one cheap GET, send no telemetry, and fail silently: offline, DNS or HTTP errors show nothing.
  A new update shows a badge and one system notification. **Skip this version** hides the badge until a newer
  commit appears; **Clear** (Settings) or **Clear skip** (sheet) undoes it.
- **Update & Restart** (in the sheet, after a confirmation): checks the checkout is clean, on `main`, with
  `origin` = `https://github.com/zyfvhcfh87-rgb/nemo-engine` (https or ssh) and only behind `origin/main`;
  stops the server gracefully (the warm-start snapshot is saved); `git pull --ff-only origin main`;
  runs `scripts/build_gui.sh` with the log streamed into the sheet (**Cancel** stops the build); then opens
  the rebuilt `build/NemoEngine.app` and quits. The new instance loads the model again if it was loaded, starts the
  server unloaded if it was idle-unloaded, and leaves it stopped if it was stopped. If the build fails, the old
  app keeps running, shows the error and the tail of the log, and restarts the server as it was; the checkout
  is then pulled but not built, and **Rebuild & Restart** finishes the job once the error is fixed.
- **Security.** Only `https://api.github.com`, `https://github.com/zyfvhcfh87-rgb/nemo-engine` and
  `https://objects.githubusercontent.com` are contacted; a redirect anywhere else is refused. No script from the
  network is ever run: the build script is the one in your checkout after a fast-forward of the canonical
  repository's `main`. Timeouts are 10 s at most; a failed check never blocks startup.
- **Troubleshooting.**
  - *"uncommitted changes in … ; commit or stash first"* — `git status` in the checkout; commit, stash or
    discard, then **Check Again**. Build output (`build/`, `gui/.build/`) is ignored and does not count.
  - *"on branch 'x', not main"* — `git switch main`. *"diverged"* / *"ahead of origin/main"* — your local
    `main` has commits GitHub does not; updates never force, so reconcile by hand (e.g. move them to a branch).
  - *"origin is …, not the canonical repository"* — the app only updates from the canonical repository.
  - *"This build cannot update itself"* — the app was not built from a git checkout (or with
    `NEMO_NO_SOURCE_ROOT=1`); clone the repository and build it with `scripts/build_gui.sh`.
  - The relaunch opens `<checkout>/build/NemoEngine.app`; a copy elsewhere (e.g. `/Applications`) is not replaced.

Design: [design-gui-app.md](design-gui-app.md) §11. Report: [REPORT-p5.md](reports/REPORT-p5.md).
