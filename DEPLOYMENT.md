# Deploying the dashboard on Streamlit Community Cloud

🔗 **Live app:** https://yelp-sentiment-spark.streamlit.app/

**Java version.**
- **Cloud: Java 21.** The servers now run Debian *trixie*, which has no Java 17 package, so `packages.txt` installs `openjdk-21-jre-headless`.
- **Local Windows: Java 17 is fine.** Spark 4.0 supports both Java 17 and Java 21.

**Why Streamlit Community Cloud, and not Vercel?** Vercel runs static sites and short serverless functions. A Streamlit app is a long-running Python server that keeps a WebSocket open to each browser, and our Spark mode also needs a Java process. Streamlit Community Cloud runs exactly this kind of app, and it is free.

> These steps follow the Streamlit Community Cloud interface as we know it. The documentation site could not be reached while this file was written, so if a label or limit in the web interface looks different, trust the interface and the official docs: <https://docs.streamlit.io/deploy/streamlit-community-cloud>.

## What the deployed app uses

| Needed at runtime | Where | Size |
|---|---|---|
| App code | `dashboard/` (entry point `dashboard/app.py`) | small |
| Python packages | `dashboard/requirements.txt` (next to the entry point) | – |
| Java for Spark | `packages.txt` at the repository root (`openjdk-21-jre-headless`) | – |
| Theme, fonts, static files | `.streamlit/config.toml` at the repo root, `dashboard/static/` | 0.3 MB |
| 10 aggregated Spark tables | `dashboard/assets/data/` | 0.2 MB |
| Trained Spark PipelineModel | `dashboard/assets/sentiment_model/` | 1.0 MB |
| Exported model weights (fallback) | `dashboard/assets/model_weights.json` | 2.1 MB |

**Total data: about 3.3 MB.** No raw data is needed, neither `reviews_clean.parquet` nor any review text:
- **What the app shows:** every number was aggregated with Spark before (`04_dashboard_data.ipynb`).
- **What stays local:** the two files with raw review text, `example_reviews` and `llm_eval_sample`, are git-ignored because of the Yelp Dataset licence.
- **What changes without them:** in the cloud, the "Real reviews" section is left out, and "Random review" uses the Phase 3 demo sentences.

### Spark on a small server, and the fallback
- **Spark settings:** the Spark mode starts a small local session (`local[1]`, 1 GB driver memory; change them with the secrets `SPARK_MASTER` / `SPARK_DRIVER_MEMORY`).
- **Windows-only code:** the Java file-system adapter and `C:\spark_tmp` run only on Windows; on Linux they are skipped.
- **When Java or Spark cannot start** (missing Java, not enough memory), the Try It page switches to the **exported weights**: the same trained model's vocabularies, IDF and coefficients, applied in pure Python. The answer card then says so honestly: "Engine: Spark-trained model (exported weights, Spark unavailable on this server)".
- **Proof that the fallback gives the same answers:** a parity test (`dashboard/tests/test_parity.py`). On the 200 held-out test reviews plus 16 edge cases, the labels are identical and the probabilities differ by less than 1e-6 (measured: 3e-16).
- **What stays Spark:** all data processing and training were done with Spark. Only cloud **inference** may use the exported weights.

## Step by step

### 1. Prepare the repository (once)
1. Commit and push to `main`:
   - the dashboard code;
   - `dashboard/assets/` (the `.gitignore` already includes only the allowed files);
   - `packages.txt`, `DEPLOYMENT.md`.
2. Check that `.streamlit/secrets.toml` is **not** in the repository (`git ls-files | grep secrets` must print only `secrets.toml.example`).

### 2. Connect GitHub (once)
1. Open <https://share.streamlit.io> and sign in with **GitHub** (account `Abo0wael`).
2. **The repository is private.** When Streamlit asks for GitHub permissions, allow access to **private repositories**:
   - On the workspace settings page, the GitHub connection must show private-repo access.
   - If you only granted public access, open *Settings → Linked accounts → GitHub* (or *Account settings*) and re-authorise with private access.
   - Only the owner of the repository (or someone with admin/write access) can deploy it.

### 3. Create the app
1. Click **Create app** (top right), then choose **"Deploy a public app from GitHub"** (the wording may be "Yup, I have an app").
2. Fill in:
   - **Repository:** `Abo0wael/yelp-sentiment-spark`
   - **Branch:** `main`
   - **Main file path:** `dashboard/app.py`
   - **App URL:** choose a name, e.g. `yelp-sentiment-spark` → `https://yelp-sentiment-spark.streamlit.app`
3. Click **Advanced settings**:
   - **Python version:** choose **3.11** (3.12 also works; PySpark 4.0.5 supports 3.10–3.13). It cannot be changed later without deleting and redeploying the app.
   - **Secrets:** paste, with your own key:
     ```toml
     GROQ_API_KEY = "paste-your-groq-key-here"
     ```
     The app reads it with `st.secrets` (and also from an environment variable of the same name). The key is never in the repository.
4. Click **Save**, then **Deploy**.

### 4. First boot (what you will see)
1. **"Your app is in the oven"** with a build log on the right:
   - `apt-get` installs `openjdk-21-jre-headless` (from `packages.txt`);
   - `pip` installs `dashboard/requirements.txt`. PySpark is about 300 MB, so the first build takes **5–10 minutes**.
2. The app opens on the Overview page. The top-right pill should read **"Spark exports · 1 recorded table"**:
   - the yearly table of the timeline is copied from the notebook output;
   - everything else comes from the Spark exports.
3. **Try It → Spark Model → Analyze:**
   - The first prediction starts Java and Spark; this takes **20–60 s** on the small server.
   - If Spark starts, the card says *Engine: Spark PipelineModel*.
   - If it cannot (memory), it says *Engine: Spark-trained model (exported weights, …)* and answers instantly.
4. **Try It → LLM:** this needs the `GROQ_API_KEY` secret. Without it, the card explains how to add it.

### 5. If the app runs out of memory
Community Cloud apps have a limited amount of RAM (about 1 GB; check your workspace's limits). Spark + Java is the largest part. The symptoms are a crashed app ("Oh no. Error running app"), or a restart while the Spark model loads.

Options, from easiest:
1. Do nothing. If Spark cannot start, the Try It page already falls back to the exported weights, which give identical answers. Refresh the page once.
2. Lower Spark's memory in the app's **Settings → Secrets** and reboot from the app menu ("⋮ → Reboot app"):
   ```toml
   SPARK_DRIVER_MEMORY = "512m"
   ```
3. Remove Java from the cloud build so Spark is never tried there:
   - empty `packages.txt` (or delete it) and push;
   - the app then always uses the exported weights in the cloud, and the engine label says so;
   - locally, Spark keeps working as before.

### 6. Private app: who can see it
- **Who can open it:** an app deployed from a **private** repository is private. Only you, and the people you invite, can open it after signing in.
- **How to invite:** open the app, click **Share** (top right), and add your teammates' and instructor's e-mail addresses (they need a Streamlit / GitHub / Google login).
- **Limit:** a workspace can have only a limited number of private apps (historically one); public repositories can have unlimited public apps.
- **For the discussion:** the shared link is `https://<your-name>.streamlit.app`. Put it in the README line "Live demo".

### Troubleshooting the build

| Build log message | Cause | Fix |
|---|---|---|
| `Package openjdk-17-jre-headless has no installation candidate` | Streamlit Cloud runs Debian trixie, which only packages Java 21 | Use `openjdk-21-jre-headless` in `packages.txt` (already done) |
| `ModuleNotFoundError` during start | A package is missing from `dashboard/requirements.txt` | Add it there, push, and the app rebuilds |

### 7. Updating
Every push to `main` redeploys the app automatically within a minute. To restart it by hand, use the app menu **⋮ → Reboot app**.
