# REPORT-p5 — In-app updates: update check, source-checkout install, Update & Restart (issue #11)

Branch `p5` off main `f4b68ab`. Design: `docs/design-gui-app.md` §11, which is the spec here. The task brief forbade
calling GitHub, so the text of issue #11 was not fetched (no `gh`, no API calls). §11 already holds the requirement
and the user's v1 decision: **v1 is source-checkout mode only**, and `app.updates.channel` defaults to `main`.

All tests run offline:
- Update checks go to a fake transport, a localhost stub server (XCTest), or `tests/update_fixture.py` on
  127.0.0.1 (smoke). None of them contact GitHub.
- The installer tests use throwaway git repositories under `$TMPDIR`: a bare "origin", a seed clone and a work
  clone. Their `scripts/build_gui.sh` is a fake that writes a stub `.app`.
- Server suites use the synthetic models (`build/diag_synth`, `tests/orch_synth.hpp`).

Nothing opens `weights/**`, a real tokenizer or model file, or `~/Downloads/**`. No test starts `nemo serve` on
real weights. The real check against GitHub and the real Update & Restart are parent-run (§7).

## 1. File map

New

| File | What |
|---|---|
| `gui/Sources/NemoKit/Updates.swift` | The update check and everything around it except the installer (list below). |
| `gui/Sources/NemoKit/SourceUpdater.swift` | The source-checkout installer and its process runner (list below). |
| `gui/Sources/NemoEngineApp/UpdateController.swift` | `@MainActor @Observable` glue (list below). |
| `gui/Sources/NemoEngineApp/Views/Updates.swift` | The update UI (list below). |
| `gui/Tests/NemoKitTests/UpdateCheckerTests.swift` | 23 tests (§5). |
| `gui/Tests/NemoKitTests/SourceUpdaterTests.swift` | 17 tests on throwaway git repos (§5). |
| `tests/update_fixture.py` | A local stand-in for the GitHub API on 127.0.0.1. Scenarios: `newer`, `same`, `releases`, `redirect`. Writes a port file, logs every request as JSONL, and exits on its own after `--max-seconds`. |

`Updates.swift` contains:
- **Build identity:** `BuildInfo`, read from `Info.plist`.
- **Version and repo types:** `SemVer`, and `CanonicalRepo`, which matches the `origin` URL.
- **Network safety:** `HostAllowlist`. The URLSession transport is ephemeral, sends no cookies, uses no cache and
  blocks redirects.
- **The check:** `UpdateChecker` covers both channels.
- **Presentation and scheduling:** `UpdatePresentation` decides badge, notification and message. `UpdateScheduler`
  handles off / launch / daily.
- **Relaunch support:** `UpdateDefaults` (stored in UserDefaults), `RelaunchMarker` and `RelaunchArgs`.
- **Diagnostics:** `UpdateDiagnostic`, the `--update-check-json` mode.

`SourceUpdater.swift` contains:
- **Process runner:** `PosixCommandRunner`. It uses `posix_spawn` in a new process group and streams combined output
  line by line. Timeout and cancel send SIGTERM to the group, then SIGKILL after 3 s.
- **Build log:** `BuildLog` classifies lines (step, error, warning, built app) and keeps a capped tail.
- **Eligibility:** `SourceEligibility` and `SourceUpdater.eligibility`.
- **Install:** `SourceUpdater.install` runs stop server → pull → build → relaunch through `InstallHooks`.

`UpdateController.swift` contains:
- the schedule;
- manual and automatic checks;
- skip and clear;
- eligibility;
- install / cancel / relaunch;
- quit while an install is running.

`Views/Updates.swift` contains:
- the dev-build badge;
- the Dashboard "Updates" rows;
- the Settings "Updates" section;
- the update sheet: info, source state, install progress with a streaming log, and the outcome.

Changed

| File | Change |
|---|---|
| `gui/Resources/Info.plist` | `NemoSourceRoot` (empty in the template). |
| `scripts/build_gui.sh` | Embeds `NemoSourceRoot` = the checkout's absolute path when `git rev-parse --show-toplevel` succeeds. `NEMO_NO_SOURCE_ROOT=1` turns this off. `CFBundleShortVersionString` and `NemoBuildCommit` (with `-dirty`) were already embedded. The bundle is assembled and signed in `build/.staging/` and swapped in at the end, so a failed (in-app) build leaves the previous app intact. |
| `gui/Sources/NemoKit/Config.swift` | `UpdateCheckMode` and `UpdateChannel`, `NemoConfig.Updates`, and the `app.updates` codec. A wrong type is reported per key, and unknown keys are kept. |
| `gui/Sources/NemoKit/Validation.swift` | `skipped_version` must be printable ASCII without spaces, at most 128 bytes (error, fix = "Clear"). `auto_download = true` gives a warning ("not used in v1"). |
| `gui/Sources/NemoEngineApp/App.swift` | `--update-check-json` diagnostic mode, which runs before any UI or single-instance check. `--nemo-relaunch-after <pid>` waits for the old app to exit before `SingleInstance.enforce`. The app menu gets "Check for Updates…" (⌘U). Quitting during an install cancels it first. |
| `gui/Sources/NemoEngineApp/AppModel.swift` | Owns `UpdateController`. At launch it reads the relaunch marker and restores the server (see below). The update notification is gated on `check != off`. `start(eager:)` / `--load-on-start eager`. The server cannot be started while an update holds it. |
| `gui/Sources/NemoEngineApp/Views/{Dashboard,Advanced,MenuContent}.swift` | The update sheet on the main window, an "Updates" section on the Dashboard, a Settings section, and a menu-bar badge plus a footer (version, dev badge, "Check for Updates…"). |
| `gui/Sources/NemoSmoke/Smoke.swift` | `nemo-gui-smoke --update-check-json` runs the same diagnostic. It is the smoke fallback when no `.app` was built. |
| `src/server/config.{hpp,cpp}` | `ServeConfig::updates`: the server validates `app.updates.*`, round-trips them in `config_json`, and ranks them restart tier on PUT. The GUI's full-document PUT therefore neither fails on these keys nor loses them. |
| `tests/test_serve.cpp` | `kGuiDefaultDoc` gains `app.updates`. New unit test `config_p5`. |
| `tests/gui_smoke.sh` | A new e2e update-check case (§5). |
| `gui/Tests/NemoKitTests/{ConfigTests,TestSupport}.swift` | `testUpdateSettingsRoundTripAndValidation`. `StubHTTPServer` can send extra headers (used for 302) and sets `SO_NOSIGPIPE`. |
| `README.md`, `docs/serve-api.md`, `docs/design-gui-app.md` | README "Updates" section. The `app.updates.*` rows. The §4 example document and a §11 status line. |

The marker restores the server as follows:
- **eager:** the server was loaded.
- **lazy:** the server was running but unloaded, for example idle-unloaded.
- **none:** the server was not running.

The root `Makefile` is untouched.

## 2. Conformance (design §11)

| §11 item | Status |
|---|---|
| Version identity in `Info.plist`, read by the app | **done.** See note 1 below. |
| Check, channel `main` | **done.** See note 2 below. |
| Check, channel `releases` | **done.** `GET releases/latest`. A 404 means "no releases yet": a calm message, never an error. Versions are compared as semver; a `v` prefix, prereleases and `+build` are handled. The asset `NemoEngine-<ver>.zip` and its size are shown. |
| "Check for Updates…" in the app menu + a Dashboard status row | **done.** See note 3 below. |
| Automatic check off / on launch / daily, default on launch; cheap GET; no telemetry | **done.** See note 4 below. |
| System notification when something new is available | **done.** Automatic checks only. Not for a skipped key, a dirty build, or a key already notified. Muted by `check = off`. |
| Show current vs available, date, commit titles / release notes, size | **done.** Sheet: version line, available key + date, headline, ≤ 30 commit titles or release notes, asset size. Release notes are plain text; nothing in them is run or linkified. |
| Errors silent unless the user clicked | **done.** An automatic failure is only logged (debug); it never blocks startup and is not recorded as "checked". A manual failure shows a calm one-liner ("Could not check for updates (<reason>). Nothing changed; try again later."). |
| Install mode 2: source checkout | **done.** See note 5 below. |
| Build log streamed in a sheet; failure keeps the old app + log tail | **done.** See note 6 below. |
| Restart: stop server gracefully → install → re-exec → server back as it was | **done.** See note 7 below. |
| "Later" defers; skip hides the badge until the next version | **done.** Later closes the sheet. Skip stores `app.updates.skipped_version` = the available key (sha or tag); see note 8. "Clear" in Settings and in the sheet resets it. |
| Security: allowlisted hosts only; no arbitrary URLs; no auto-run of network content | **done.** See note 9 below. |
| Settings `app.updates.{check,channel,auto_download,skipped_version}` | **done.** See note 10 below. |
| Acceptance: newer commit → badge + sheet; dirty tree refused; offline silent | **done** on fixtures (§5). |
| Acceptance: "Update & Restart" on a clean checkout pulls, rebuilds, relaunches, server answers `/health` | **done** on a fake repo with a fake build script (install → relaunch hook with the rebuilt app + marker). The real end-to-end run is **parent-run** (§7). |
| Install mode 1: release bundle (download zip + `.sha256`, verify, replace `NemoEngine.app`, relaunch); "checksum mismatch aborts" | **deferred** (user decision, §11). Releases are detected and shown: version, notes, asset name and size, "(release bundles are not installed by this version)", and a "View on GitHub" link (allowlisted URLs only). Nothing is downloaded or replaced. A non-source build explains that it can't update itself. |
| `auto_download` | **deferred.** See note 11 below. |

Notes:
1. **Version identity.** `CFBundleShortVersionString` (`VERSION`), `NemoBuildCommit` (short sha, plus `-dirty`)
   and the new `NemoSourceRoot`. `BuildInfo(infoDictionary:)` is injectable, and unfilled `__X__` placeholders
   count as empty.
2. **Channel `main`.** `GET commits/main`. When main's sha starts with the build commit, the build is up to date.
   Otherwise the check calls `GET compare/<build>...<main>`, which gives the behind count and commit titles.
   - A build that is ahead of main is up to date (dev).
   - A diverged build shows "N behind, M ahead".
   - A build commit GitHub does not know still reports "main is at abc1234", without a count.
   - Every main-channel build shows a **dev build** badge, as does any dirty build or a build without a semver.
3. **Where the check appears.** The app menu has "Check for Updates…" (⌘U). The Dashboard has an "Updates" section:
   version + commit, the dev badge, "Check for Updates", the last-checked time and the update badge with
   "Details…". The menu bar shows the badge plus a footer.
4. **Automatic checks.** `off` / `launch` (5 s after launch) / `daily` (at launch if ≥ 24 h since the last check,
   then on an hourly tick). `last_check_at` is stored in UserDefaults. One GET (plus a compare) with
   `User-Agent: NemoEngine/<ver>`, no cookies and no cache.
5. **Source checkout: eligibility.** In order:
   1. `NemoSourceRoot` is set and exists.
   2. It is the top of its git checkout.
   3. `origin` is the canonical repo, over https or ssh.
   4. The tree is clean, untracked files included; otherwise the message is "uncommitted changes in <root>; commit
      or stash first".
   5. The branch is `main`.
   6. `git fetch` (refs/heads/main only, no tags).
   7. The behind count and the last 30 titles. A build that is only ahead, or that has diverged, is refused, and
      the updater never forces.

   Install: `git pull --ff-only` → `bash scripts/build_gui.sh` → relaunch.
6. **Build log and failure.** The sheet shows the stage ("Stopping server… Pulling… Building… Relaunching…") and a
   live log. Cancel kills the whole build process group. On failure the old app stays and keeps running, and the
   server is restored. The sheet then shows the failure message (the outcome keeps the last 40 log lines), the full
   log with error lines in red, and **Rebuild & Restart**. Rebuild &
   Restart is also offered when the checkout is already newer than the running app.
7. **Restart.** The server's state is captured first (§1). The server is stopped through the normal graceful stop,
   which saves the arena snapshot. While an update holds the server, nothing can start it. The rebuilt `.app` opens
   as a new instance with `--nemo-relaunch-after <pid>`, and the old app quits. The new instance waits for the old
   pid, then reads the relaunch marker (valid 10 min) and starts the server eager or lazy. On any failure the old app
   restores the server itself.
8. **Skip.** A sha prefix of ≥ 7 characters matches, and a skipped release also matches its semver equal.
9. **Security.** https on 443 only, to:
   - `api.github.com`;
   - `objects.githubusercontent.com`;
   - `github.com/zyfvhcfh87-rgb/nemo-engine/…`.

   Redirects off that list are blocked and nothing is fetched from them; this is tested. Userinfo URLs are
   refused. The only base-URL override is the diagnostic `--update-base-url`, and only for a loopback `http` URL;
   anything else exits 2. The installer runs `git` and the checkout's own `scripts/build_gui.sh`, never anything
   downloaded. It uses `GIT_TERMINAL_PROMPT=0` and a fixed PATH, and clears `GIT_DIR` and related variables.
10. **Settings.** In `Config.swift`, `Validation.swift` and the Settings UI. The server validates them, keeps them
    across PUTs and ranks them restart tier, so the GUI never shows a restart banner for them. `kGuiDefaultDoc` is
    updated and `testDesignDocumentIsTheDefault` passes.
11. **`auto_download`.** The key is stored, validated and round-tripped. The UI says "not used in this version", and
    `true` gives a validation warning.

Also deferred, with the release-bundle path:
- `.sha256` verification;
- the "rename old → new → delete old on next launch" helper;
- replacing a copy in `/Applications`.

A source build always relaunches `build/NemoEngine.app` from its checkout.

## 3. Contracts as implemented

### 3.1 `Info.plist` keys (written by `scripts/build_gui.sh`)

| Key | Value | Read as |
|---|---|---|
| `CFBundleShortVersionString` | `VERSION` (e.g. `0.1.0`) | `BuildInfo.version`; a semver only on the releases channel |
| `NemoBuildCommit` | `git rev-parse --short HEAD`, plus `-dirty` if `git status --porcelain` is non-empty | `BuildInfo.commit` / `commitHash` / `isDirty` |
| `NemoSourceRoot` | the checkout's absolute path, or `""` (no git, or `NEMO_NO_SOURCE_ROOT=1`) | `BuildInfo.sourceRoot`; `""` → not a source build → "cannot update itself" |

### 3.2 `config.json` `app.updates`

```json
"app": { "updates": { "check": "launch", "channel": "main", "auto_download": false, "skipped_version": null } }
```

| Key | Values | Server (P5) |
|---|---|---|
| `check` | `off` \| `launch` \| `daily` | validated, round-tripped, restart tier |
| `channel` | `releases` \| `main` | same |
| `auto_download` | bool (unused in v1) | same |
| `skipped_version` | `null` or a commit sha / tag (printable ASCII, no spaces, ≤ 128 bytes) | same; `null` clears |

A document without `app.updates` (P1–P4) gets the defaults. A bad key rejects the whole PUT and names the key.

### 3.3 Requests

The base URL is `https://api.github.com/repos/zyfvhcfh87-rgb/nemo-engine`. Every request sends:
- `Accept: application/vnd.github+json`
- `X-GitHub-Api-Version: 2022-11-28`
- `User-Agent: NemoEngine/<VERSION>`, or `NemoEngine/dev` if there is no version

The request timeout is at most 10 s.

| Channel | Requests | Result |
|---|---|---|
| `main` | `GET /commits/main`; then, unless main's sha starts with the build commit, `GET /compare/<build>...<main-sha>` | `up_to_date(dev)` \| `available{key = main sha, behind, ahead, titles}` \| `error` |
| `releases` | `GET /releases/latest` | 404 → `no_releases`; newer semver → `available{key = tag, notes, asset}`; else `up_to_date` |

### 3.4 Diagnostic mode (used by `tests/gui_smoke.sh`)

```
NemoEngine.app/Contents/MacOS/NemoEngine --update-check-json [--update-base-url http://127.0.0.1:PORT/…]
    [--update-channel main|releases] [--update-timeout S] [--build-commit C] [--build-version V]
```

It prints one JSON line and exits 0. The line has these fields:

```
{result, key, behind, ahead, headline, titles, summary, dev, channel, build{version,commit,source_root},
auto{badge,notify,message}, manual_message}
```

Any non-loopback base URL exits 2 before any request. Without a base URL, the mode would contact GitHub. Tests always
pass a loopback base URL; the default is for the parent's manual check (§7).

### 3.5 Relaunch

UserDefaults `pendingStartServerAfterUpdate` holds `{"start": "none"|"lazy"|"eager", "fromCommit": …, "at": …}`.
It is read once, at the next launch, and ignored after 600 s. The argument `--nemo-relaunch-after <pid>` makes the
new instance wait up to 20 s for the old one to exit before the single-instance check.

## 4. How to use

- **Check:** NemoEngine menu → **Check for Updates…** (⌘U), the Dashboard "Updates" section, or the menu-bar footer.
- **Install:** in the sheet, **Update & Restart**. It is available only in a source build whose checkout is clean,
  on `main`, from the canonical origin, and behind.
- **Skip or defer:** **Skip this version** hides the badge until main moves again. **Later** closes the sheet.
- **Settings:** Settings → Updates: automatic check, channel, and skipped version with **Clear**.
- **From a terminal:**

  ```bash
  build/NemoEngine.app/Contents/MacOS/NemoEngine --update-check-json   # one JSON line
  ```

## 5. Test evidence

### 5.1 Full suite set

Run on this branch, synthetic models only, on the final tree (2026-12-19, this Mac).

| Command | Result |
|---|---|
| `bash scripts/build_gui.sh --check` | exit 0 (35 s, incremental). XCTest 127 tests, 1 skipped (the opt-in Keychain test), 0 failures. That count includes 23 `UpdateCheckerTests`, 17 `SourceUpdaterTests` and 1 new `ConfigTests`. Headless smoke: 7 cases, 110 checks, 0 failed (unchanged). Update-check e2e: 19 checks, 0 failed. The bundle is built through `build/.staging` and verifies with `codesign --verify --deep --strict`. Its Info.plist has `0.1.0`, `f4b68ab-dirty` (the uncommitted P5 tree) and `NemoSourceRoot` = this worktree. |
| `bash tests/run_serve.sh opt` | exit 0 (34 s). Unit 26 tests / 1291 checks (P4: 25 / 1255; the new `config_p5` adds 36). Integration 24 tests / 365 checks. 0 failed. |
| `bash tests/run_serve.sh san` | exit 0 (129 s). ASan + UBSan, same counts: 26 / 1291 and 24 / 365, 0 failed. |
| `bash tests/run_metal.sh all` | exit 0: 25/25 tests, 261 checks |
| `bash tests/run_orchestrator.sh` | exit 0: 21/21 tests, 324 checks |
| `bash tests/run_diag.sh all` | exit 0: 13/13 (647 checks) and 8/8 (282 checks) |
| `make test-router` | exit 0: 29/29 tests, 553 checks |
| `make -f tests/kvsam.mk test-kvsam` | exit 0: 19/19 tests, 18 628 checks |
| `bash tests/run_eval.sh all` | exit 0: 10/10 (2076), 13/13 (363), 10/10 (322) |
| `bash tests/run_longctx.sh all` | exit 0: opt 7/7 tests, 34 checks, max RSS 186 MB; san (`--quick`) 7/7, 33 checks |

The engine suites (metal through longctx) match the P4 numbers exactly. This branch changes nothing they link; only
`src/server/config.*` and `tests/test_serve.cpp` change on the C++ side.

### 5.2 New tests

**`UpdateCheckerTests` (23).** They use a `FakeTransport` and a localhost `StubHTTPServer`, and make no outside
network calls.
- **`testBuildInfoFromInfoPlist`**
  - version, commit, `-dirty`, source root;
  - `__X__` placeholders count as empty;
  - `displayVersion`;
  - the dev-build rule.
- **`testBuildScriptEmbedsTheKeysTheAppReads`:** the Info.plist template and `build_gui.sh` carry all three keys.
- **`testSemVerOrdering`:** a `v` prefix, prereleases, `+build`, and junk.
- **`testCanonicalOrigin`:** https / ssh / scp-style, `.git` or `/`, any case. Forks, other hosts and look-alike
  names are refused.
- **`testHostAllowlist`**
  - Allowed: the three hosts on 443 only, and `github.com` only under the repo.
  - Refused: http, userinfo, other ports, `api.github.com.evil.com`.
  - Extra bases: matched by path prefix.
- **`testMainNewerCommitIsAvailableWithBehindCount`:** the exact request paths and headers; 3 behind; titles
  newest-first; the summary text.
- **`testMainSameCommitIsUpToDate`:** a prefix match, with no compare request.
- **`testMainBuildAheadOrDiverged`:** GitHub `behind` → up to date; `diverged` → available with both counts.
- **`testMainUnknownCommitStillReportsNewerMain`:** compare 404 → "main is at …".
- **`testDirtyBuild`:** compared on its base commit, never notified, dev badge.
- **`testBuildWithoutCommitCannotCompare`:** `noCommit` → a calm error.
- **`testReleasesLatest`:** 404 → `no_releases`; newer, older and equal tags; the asset name and size; notes.
- **`testHTTPErrorsAndBadJSONAreErrors`:** 403 / 500 / bad JSON / missing sha.
- **`testRealTransportSendsHeadersAndParses`:** the real `URLSessionUpdateTransport` against the stub server.
- **`testRedirectToAnotherHostIsBlocked`:** a 302 to `evil.example.com` → an error naming the host and
  "blocked"; the stub saw exactly one request.
- **`testRedirectInsideTheAllowedBaseIsFollowed`.**
- **`testDisallowedHostIsNeverContacted`:** a base URL off the list fails before any socket is opened.
- **`testOfflineAndTimeoutFailFastAndSilently`**
  - A closed port gives an error within 3.5 s.
  - A server stalled for 2.5 s, with a 0.5 s timeout, gives "timed out" within 2.4 s.
  - The automatic presentation is silent (no badge, notification or message); the manual one is a calm message.
  - A requested timeout of 60 s is capped at 10 s.
- **`testSkipLogic`:** exact, sha-prefix ≥ 7 and semver-equal matches. A newer key un-skips; the already-notified
  key is not notified again.
- **`testScheduler`** (fake clock):
  - off / launch / daily;
  - 24 h boundaries;
  - the clock going back;
  - errors are not recorded;
  - `secondsUntilDue`.
- **`testRelaunchMarker`**
  - the intent from each server phase;
  - the marker is read once, and another instance sees it;
  - a stale marker (1 h) is dropped and cleared;
  - `--nemo-relaunch-after` parsing (pid ≤ 1 rejected);
  - `waitForExit` on a dead pid and on a live one.
- **`testDiagnosticMode`:** the JSON line's shape; a non-loopback base → exit 2 without a request.
- **`testUserAgentWithoutVersion`:** `NemoEngine/dev`.

**`SourceUpdaterTests` (17).** Every test builds real git repositories under `$TMPDIR`:
- a bare origin, a seed clone, and the "app's checkout" clone;
- `GIT_CONFIG_GLOBAL=/dev/null`, `GIT_CONFIG_NOSYSTEM`, and a fixed identity;
- a fake `scripts/build_gui.sh` that writes a stub `build/NemoEngine.app` and prints "built …", with knobs to fail
  or to sleep.

`originMatches` is injected so that the `file://` origin counts as canonical.

The tests:
- **`testPosixRunner`:** exit status, combined output in order, cwd, env, timeout → SIGTERM, spawn failure → 127.
- **`testRunnerCancellationKillsTheGroup`:** cancelling kills the child *and* its grandchild (process group).
- **`testBuildLogParsing`:** `== step`, `error:` / `make: ***` / `fatal:` lines, warnings, `built X.app`, the cap
  and `dropped`, `tail`.
- **`testNotASourceBuildIsUnavailable`:** no root, or the root is gone.
- **`testNotAGitCheckoutOrNotItsTop`.**
- **`testUpToDateAndRebuildState`:** at origin/main; a different build commit → `needsRebuild`.
- **`testBehind`:** after `git fetch`: 2 behind, titles, heads.
- **`testDirtyTreeIsRefused`:** an untracked file *and* a modified tracked file each give the exact "uncommitted
  changes in <root>; commit or stash first". Ignored build output does not count. Install refuses and runs no
  hook.
- **`testWrongOriginIsRefused`:** a fork URL and a missing `origin` are refused. The canonical https and ssh URLs
  pass with fetch off.
- **`testWrongBranchOrDetachedIsRefused`.**
- **`testDivergedOrAheadIsRefused`:** ahead-only and diverged are both refused; install leaves HEAD where it was.
- **`testUpdateAndRestartSuccess`:** hook order intent → stop → relaunch; the work clone fast-forwarded to origin;
  the build ran in the root; the relaunch URL is `<root>/build/NemoEngine.app`; the marker carries the intent;
  stages in order; log lines streamed.
- **`testBuildFailureKeepsTheOldAppAndOffersRebuild`:** a failing build → `failed(.building, canRebuild: true)`
  with the error lines in the tail. The server is restored with the captured intent and there is no relaunch. Then
  `.rebuild` with the build fixed → relaunched, without pulling again.
- **`testCancelDuringBuild`:** a sleeping build is cancelled → `cancelled(canRebuild: true)`. The build's pid is
  gone and the server is restored.
- **`testPullFailureAndRelaunchFailure`** (scripted `FakeRunner`):
  - `pull --ff-only` failing with "Not possible to fast-forward" → `failed(.pulling)`, and the server is restored;
  - an offline `git fetch` ("Could not resolve host") → `failed`, not `refused`.
- **`testRelaunchFailureRestoresTheServer`.**
- **`testDefaultEnvironment`:** PATH entries, `GIT_TERMINAL_PROMPT=0`, `GIT_DIR` and related variables removed.

**`ConfigTests.testUpdateSettingsRoundTripAndValidation`**
- defaults;
- every value round-trips byte for byte, and "Clear" writes `null`;
- a P1–P4 document without `app.updates` gets the defaults, which are written back;
- wrong types keep the defaults and name each key; a non-object `app.updates` is reported;
- validation: an empty, spaced, tab, non-ASCII or 129-byte skip is an error with fix "Clear" (128 bytes and
  `v0.2.0` pass); `auto_download` gives a warning;
- `src/server/config.cpp` validates the same four keys with the same enums.

`testDesignDocumentIsTheDefault` (the §4 example equals the GUI's default document) passes with the new `updates`
block.

**`test_serve.cpp` `config_p5` (36 checks)**
- `kGuiDefaultDoc` parses, and `config_json` writes `app.updates` back unchanged. A P1–P4 document without it gets
  the defaults.
- Every value round-trips, unknown keys included; `null` clears; a release tag is accepted.
- Validation names each bad key: `check`, `channel`, `auto_download`, a spaced, numeric or 129-byte
  `skipped_version` (128 bytes passes), and a non-object `app.updates`.
- PUT puts the keys in `needs_restart`: not applied live, waiting in `next`. A bad update key rejects the whole
  PUT.
- `--config` with a bad key is a usage error naming it.

**`tests/gui_smoke.sh` update case (e2e).** The real app binary from `build/NemoEngine.app`, in
`--update-check-json` mode, runs against `tests/update_fixture.py` on 127.0.0.1. It goes through the real
URLSession transport and the host allowlist.
- **`newer`:** available, `behind` 3, 3 titles, the badge text. Notify only if the build is not dirty.
- **Build identity:** read from the bundle's own Info.plist, and `NemoSourceRoot` = this checkout.
- **`same`:** the app's own commit → up to date (dev), no badge, no notification.
- **`releases`:** 404 → `no_releases`, silent.
- **`redirect`:** a 302 to `evil.example.com` → error "blocked"; silent when automatic, calm when manual; and the
  fixture log shows nothing followed it.
- **`https://example.com` as base:** exit 2.
- **Request log:** `commits/main`, `compare`, `releases/latest`; every request has
  `User-Agent: NemoEngine/<VERSION>` and `Accept: application/vnd.github+json`, and none has a cookie.

## 6. Decisions (where §11 or the brief left a choice)

1. **Compare direction.** `compare/<build>...<main>`: GitHub's `ahead_by` is the number of commits the build lacks.
   The status `behind` means the build is *ahead* of main and is treated as up to date (dev). `diverged` is reported
   as available with both counts, and the installer then refuses it ("diverged … never force").
2. **A build commit GitHub doesn't know**, for example local commits not yet pushed: the compare fails, so the check
   reports "main is at abc1234" without a count instead of claiming up to date. The sheet's local `git fetch` check
   then shows the real state, such as "local main is N commits ahead of origin/main (not pushed yet): there is
   nothing to pull".
3. **Dirty builds.** They get the dev badge, are never notified, and are compared on their base commit. The installer
   refuses them anyway because the tree is dirty, so a notification would only nag.
4. **Untracked files count as dirty** (`--untracked-files=normal`), because `git pull` could fail on them or a
   rebuild could include them. Gitignored files don't count.
5. **The server cannot be started while an update holds it.** From "Stopping server…" until the relaunch or the
   restore, `start()` refuses with a toast, so a click or the launch path cannot start a server whose binary is being
   rebuilt. Quitting mid-install cancels the build (its process group is killed) and does not restore the server.
6. **Manual during automatic.** "Check for Updates…" while an automatic check is in flight presents that check's
   result as manual (sheet + message) instead of starting a second request.
7. **`app.updates.*` are restart tier on the server.** The GUI does not show the restart banner for `app.*` keys
   (except `log_level`), and the app reads them live from its own config, so changes apply at once in the GUI.
8. **Info.plist, not `/admin/status.build`.** The app reads its own identity from the bundle. The server binary is
   built by the same script into the same bundle, so one update moves both, as §11 says.

## 7. Parent checklist (real network / real app; nothing here was run by this task)

Do these after merging `p5` into main and **pushing** main, so that GitHub knows the build commit. Build with
`bash scripts/build_gui.sh` in the main checkout (`~/nemo-engine`, clean tree, on `main`, origin = the canonical
repo).

1. **Identity.**

   ```bash
   plutil -p build/NemoEngine.app/Contents/Info.plist | grep -E 'ShortVersion|NemoBuildCommit|NemoSourceRoot'
   ```

   Expect `0.1.0`, the pushed short sha (no `-dirty`) and `~/nemo-engine`.
2. **Real check, up to date.** `build/NemoEngine.app/Contents/MacOS/NemoEngine --update-check-json` →
   `"result":"up_to_date","dev":true`. In the app, ⌘U → sheet "NemoEngine is up to date (dev build <sha>, main)."
   with the dev badge, and the source state "up to date". The Dashboard shows the last-checked time.
3. **Local fixture → badge + sheet.**

   ```bash
   python3 tests/update_fixture.py --new-sha 0123456789abcdef0123456789abcdef01234567 --same-sha "$(git rev-parse HEAD)" --behind 3 --port-file /tmp/upd.port
   …/NemoEngine --update-check-json --update-base-url "http://127.0.0.1:$(cat /tmp/upd.port)/newer"
   ```

   Expect `available`, `behind` 3 and 3 titles. This is the same path `tests/gui_smoke.sh` runs.
4. **Dirty tree refused.** `touch ~/nemo-engine/x.tmp`, then click "Check for Updates…": the sheet says
   "uncommitted changes in ~/nemo-engine; commit or stash first" and Update & Restart is disabled. Then `rm x.tmp`.
5. **Real Update & Restart.**
   1. Push one trivial commit to main from elsewhere (or check out `HEAD~1` of main in the checkout, build, and go
      back to `main` with `git reset --hard HEAD~1`, so origin is 1 ahead).
   2. Load the model in the app.
   3. Click ⌘U → "Update available — 1 commit behind" → **Update & Restart**.
   4. Watch: Stopping server… → Pulling… → Building… (live log) → the app quits and reopens.
   5. Expect the new commit in Dashboard → Updates, the server starting **eager**, and
      `curl -s localhost:6366/health` answering. This is the real-weight step and it is the parent's.
6. **Build failure.** Introduce a compile error in a local commit, so the tree is clean and the commit is behind
   origin, or simulate one by running from a copy. Expect the old app to keep running and the server to be restored.
   The sheet shows the error lines, the log tail and **Rebuild & Restart**.
7. **Skip.** With an update available, click **Skip this version**: the badge goes away and no notification arrives.
   Settings → Updates shows the skipped sha; **Clear** brings the badge back on the next check.
8. **Offline.** Turn Wi-Fi off and relaunch: no alert, nothing logged above debug, and startup is not delayed. ⌘U
   gives the calm "Could not check for updates (…). Nothing changed; try again later."
9. **Close issue #11** after 2 and 5 pass on the real repo. The issue text was not read by this task: calling
   GitHub was out of scope, and §11 is the spec.

## 8. Gaps / risks

- **Release-bundle install is not built** (by decision). Once releases exist and the default channel becomes
  `releases`, a non-source user still has to download manually. The sheet links the release ("View on GitHub").
- **`git pull` on a slow network** is bounded by the 120 s fetch / git timeouts. The build itself has a 60 min cap.
  Cancel always works: the whole process group is killed.
- **Bundle swap.** `scripts/build_gui.sh` now assembles and signs the bundle in `build/.staging/NemoEngine.app`
  and replaces `build/NemoEngine.app` only at the end (`rm -rf` + `mv`). Any failure (compile, copy, kernel
  check, codesign) leaves the previous bundle intact, and the running old app keeps working, including spawning
  `Contents/Helpers/nemo` again. The step that is not atomic is `rm` + `mv` itself (milliseconds).
- **`build/nemo` is rebuilt by step 1 of the script.** The app spawns `Contents/Helpers/nemo` (the bundle copy),
  not `build/nemo`, and the server is stopped before the build anyway.
- **GitHub rate limit** (60/h unauthenticated): at most a few requests per launch or day, so it isn't a concern. A
  403 is a silent error for automatic checks.
- **A relaunch from a different checkout path is not supported.** The rebuilt app is always
  `<NemoSourceRoot>/build/NemoEngine.app`.

## 9. Parent wiring

None. No root `Makefile` change is needed: `tests/gui_smoke.sh`, via `scripts/build_gui.sh --check`, runs the new
smoke case, and `tests/run_serve.sh` runs the new `config_p5` unit test.
