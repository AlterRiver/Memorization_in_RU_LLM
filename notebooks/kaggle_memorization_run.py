"""Kaggle/Colab runner for the memorization tests on open-weight models.

Kept as a .py file and converted to .ipynb by `src/build_notebook.py`, so that the
pipeline stays reviewable in git rather than buried in JSON cell arrays.

The notebook is a bootstrap and nothing more. Kaggle keeps a copy of a notebook's
cells from the day it was imported, so a cell can only change by importing the
notebook again. The cells therefore hold only what must happen before the
repository is on the machine — install, clone — and then call
`src/session_driver.py`, which is read from the checkout at `origin/main` like
the session definition `notebooks/session.json`. Changing what a session does,
or how it does it, needs a push, not a new import.

In order:
  1. note the session's start and install the pinned dependencies;
  2. clone or update the repository outside the output folder;
  3. read the session definition and check the checkout supports it;
  4. rebuild every dataset and verify its SHA-256 against the frozen registry;
  5. confirm the hardware and that 4-bit loading works in this image;
  6. run each model at its pinned revision, logging every prompt and response;
  7. summarise. Everything the session produced is in one folder,
     /kaggle/working/<session id>: download that folder.
"""

# %% [markdown]
# # Memorization tests on open-weight models
#
# **Run All. Nothing in this notebook needs editing.**
#
# What this session runs — the models, the plan, the prompting mode, the dataset
# group and the seed — is defined in `notebooks/session.json`, and how it runs in
# `src/session_driver.py`, both read from the repository below. To change either,
# edit the file and push; this notebook stays as it is.
#
# Every step before the run is a precondition and is meant to stop the notebook if
# it is not met. The outputs of the session are copied into one folder,
# `/kaggle/working/<session id>`, as each run finishes; the repository itself is
# cloned outside `/kaggle/working`, so it is not part of the output.
#
# Two Kaggle secrets (Add-ons → Secrets): `GITHUB_TOKEN`, a fine-grained GitHub
# token with read-only access to this repository's contents (the repository is
# private), and `HF_TOKEN` for the model downloads.

# %% configuration
REPO_URL = "https://github.com/AlterRiver/Memorization_in_RU_LLM.git"

# %% [markdown]
# ## Install
#
# The first line records when the session started: the runner stops starting new
# cells after the number of hours the session definition allows, counted from here.
#
# `pandas` is held below 3: `tabmemcheck` relies on behaviour that changed there,
# and both `first_token_test` and `feature_completion_test` stop working, which
# would silently remove two of the four instruments. `transformers` is pinned to
# 5.14.1 and `torch` is not: hosted images ship their own torch, and pinning
# against it is a frequent cause of an environment that will not resolve, while
# the transformers version decides how a tokenizer decodes (session Y1). The
# runner enforces the same version itself before it imports transformers. The
# resolved version of every package is recorded in the results file.

# %% install
import os, sys, time, subprocess
os.environ.setdefault("SESSION_STARTED_AT", str(time.time()))

def sh(cmd):
    """Run a command and stream its output into the cell."""
    print(f"$ {cmd}", flush=True)
    process = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True,
                               encoding="utf-8", errors="replace", bufsize=1,
                               env=dict(os.environ, PYTHONUTF8="1"))
    for line in process.stdout:
        print(line.rstrip(), flush=True)
    return process.wait()

sh(f"{sys.executable} -m pip install -q 'pandas<3' 'tabmemcheck==0.1.6' "
   f"transformers==5.14.1 accelerate bitsandbytes jellyfish xgboost scipy sentencepiece protobuf")

# %% [markdown]
# ## Repository
#
# The checkout lives in the home directory, not in `/kaggle/working`, so that the
# session's output is its results and not a copy of the repository. It is fetched
# and hard-reset to `origin/main`, and its commit is printed. A fetch that fails
# stops the notebook: running a stale checkout would run old code without a word.
#
# The token from the secret `GITHUB_TOKEN` is sent as a header to each git command
# that needs it and is neither printed nor written into `.git/config`. Without the
# secret the clone is anonymous, which works only while the repository is public.

# %% repository
import base64

def github_token():
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("GITHUB_TOKEN")
    except Exception:  # not on Kaggle, or no secret attached
        return None

GITHUB_TOKEN = github_token()
print("[github] token: " + ("from the Kaggle secret GITHUB_TOKEN" if GITHUB_TOKEN
                            else "none (works only while the repository is public)"))

def git(args, cwd=None):
    """git with the token as an HTTP header for this one command."""
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    if GITHUB_TOKEN:
        basic = base64.b64encode(f"x-access-token:{GITHUB_TOKEN}".encode()).decode()
        env.update(GIT_CONFIG_COUNT="1",
                   GIT_CONFIG_KEY_0="http.https://github.com/.extraheader",
                   GIT_CONFIG_VALUE_0=f"AUTHORIZATION: basic {basic}")
    print(f"$ git {args}", flush=True)
    done = subprocess.run(f"git {args}", shell=True, env=env, cwd=cwd,
                          capture_output=True, text=True)
    for line in (done.stdout + done.stderr).splitlines():
        print(line.replace(GITHUB_TOKEN, "***") if GITHUB_TOKEN else line, flush=True)
    return done.returncode

NO_ACCESS = ("the repository could not be reached. It is private: attach a Kaggle secret "
             "GITHUB_TOKEN (Add-ons -> Secrets) holding a fine-grained token with read access "
             "to its contents, or make the repository public")
CHECKOUT = os.path.join(os.path.expanduser("~"), "Memorization_in_RU_LLM")
if not os.path.isdir(os.path.join(CHECKOUT, ".git")):
    assert git(f"clone -q --depth 1 {REPO_URL} {CHECKOUT}") == 0, NO_ACCESS
assert git("fetch -q --depth 1 origin main", cwd=CHECKOUT) == 0, NO_ACCESS + " (a stale checkout is not run)"
os.chdir(CHECKOUT)
sh("git reset -q --hard FETCH_HEAD && git clean -qfd src notebooks")
sh("git log -1 --format='REPO COMMIT: %H  %ci'")
sys.path.insert(0, os.path.join(CHECKOUT, "src"))

# %% [markdown]
# ## Session
#
# The session definition is read from the checkout, and the code is checked to
# understand every flag and plan it asks for before any weights are downloaded.

# %% session
import session_driver as driver
SESSION = driver.load_session()

# %% [markdown]
# ## Data
#
# Every dataset the session names is rebuilt from its pinned source, or taken from
# the attached Kaggle dataset when it cannot be fetched from here, and checked
# against its frozen SHA-256 before any weights are loaded.

# %% data
driver.prepare_data(SESSION)

# %% [markdown]
# ## Hardware
#
# An accelerator has to be present, and 4-bit loading has to work in this image,
# confirmed on a 1 GB model before a large one is downloaded.

# %% hardware
driver.check_hardware(SESSION)

# %% [markdown]
# ## The run
#
# For each model, `src/run_hf_gate.py` loads it at the revision pinned in
# `models.lock` and refuses to continue if the hub served a different commit; runs
# the two mock controls inside the session; executes the plan; and writes its
# results file after every cell. With `parallel` and two cards, two models run
# side by side, one per card. Each run's files are copied to the output folder as
# soon as it finishes, so a session that ends early still yields them.

# %% run
driver.run(SESSION)

# %% [markdown]
# ## Outputs
#
# Two files per run, and both are needed: the counts, and the JSONL log of every
# prompt and response, plus the console log of each run. Download the folder
# printed below.

# %% collect
driver.summarize(SESSION)
