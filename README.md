# EcoSmart: Intelligent Urban Waste Management
Contributors

Fatima — AI Agents Developer

* Developed Agent 1: Route Optimization, responsible for calculating efficient waste collection routes.
* Developed Agent 2: Fill-Level Prediction, responsible for predicting which bins will need collection.
* Contributed to application improvements and integration.

AKRAM — Application & AI Developer

* Developed Agent 3: Waste Classification.
* Worked on the initial application development and integration.
One Flask application where the three agents of Project 16 run as **a single pipeline** and produce one collection plan.

| Step | Agent | Model | What it does in the plan |
|---|---|---|---|
| 1 | Agent 2 | Linear Regression (one per bin) | Filling speed of each bin and its forecast fill level at the chosen horizon |
| 2 | Agent 1 | Decision Tree | Selects the bins to collect, using the forecast (bins that are not full yet can be selected) |
| 3 | Agent 3 | CNN (MobileNetV2) | Reads the photo of each selected bin and gives its waste type with a confidence |
| 4 | Agent 1 | K-Means + nearest-neighbor + 2-opt | Groups the selected bins into truck zones and orders each route |

## Quick start

This folder is the complete application: code, trained models and dataset. Nothing has to be added or moved.

- **Windows:** double-click **run_windows.bat**. The first run installs the libraries (several minutes); later runs start at once. It needs Python 3.11 or 3.12 (python.org, tick "Add python.exe to PATH").
- **macOS / Linux:** run `./run_mac_linux.sh` in a terminal.

The browser opens by itself; if it does not, go to http://127.0.0.1:5000. The status in the sidebar should say **Online**. Do not move `app.py` away from the `models` and `Dataset` folders.

## 1. Project structure

```text
smart-waste-management/
├── app.py
├── requirements.txt
├── run_windows.bat
├── run_mac_linux.sh
├── README.md
├── .gitignore
├── Dataset/                     (CSV files and the Empty/Full bin photos)
├── models/
│   ├── model_Garbage_Classification.keras
│   └── model_Prediction_du_remplissage_et_Optimisation_des_circuits_de_collecte_des_poubelles.joblib
├── templates/index.html
├── static/css/style.css
├── static/js/app.js
└── cache/                       (created at run time: waste types already read, uploaded photos)
```

## 2. Run locally

Windows (PowerShell, in this folder):

```powershell
py -3.11 -m venv .venv      (3.12 also works)
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000. The status in the sidebar should say **Online**. Set `FLASK_DEBUG=1` only if you want Flask's debug mode.

**First plan:** the CNN reads the photo of every selected bin once (about 170 photos), which can take a minute on a CPU. The answers are saved in `cache/waste_types.json`, so the next plans, and the next runs, are instant. If you replace the CNN file, the saved answers are discarded automatically.

## 3. The pages

- **Collection plan:** choose the horizon (minutes ahead) and the number of trucks. The plan shows the forecast, the selected bins, the waste type of every stop, the load of each truck by waste type, the distances (nearest-neighbor against 2-opt) and a map.
- **Bin inspector:** one bin through the three agents: its photo and waste type, its forecast, whether it is collected and why, and its place in the plan. You can replace the bin's photo with your own; the plan then uses it.
- **Waste classifier:** classify any photo or image URL. Choose a bin to assign the result to it.
- **Assistant:** a chat with a local Llama model (see section 9). It answers questions about the plan, a bin, a truck or the project from the live data of the application.

## 4. How the agents are connected

- **Agent 2 to Agent 1.** `predicted_fill = clip(fill_now + slope_per_min * horizon, 0, 100)`. The controller tree is trained for the chosen horizon on the target "forecast fill >= 86% or `collection_required`", as in the integration notebook. The tree saved in the bundle was trained at 8 minutes and only splits on `fill_now`, so it would ignore the horizon; it is not used for the plan. The saved `agent1_classifier` (current state only) is still shown in the bin inspector next to the forecast-aware tree, so the effect of Agent 2 is visible.
- **Agent 3 to the plan.** Each bin has its own photo: row *i* of `sensor_dataset.csv` is the *i*-th bin (BIN_001 to BIN_304) and names its image. The app checks this at start-up by comparing the 08:00 fill level and weight of all 304 rows with the digital-twin file, and links no photo if any row differs. The CNN reads that photo and its waste type is attached to every stop and to the load of every truck. Answers below 60% confidence are flagged "check by hand". The dataset's own category (clinical, dry_recyclable, general_rubbish, organic) is shown next to the CNN answer.
- **Agent 1 routing.** K-Means (k = number of trucks) groups the selected bins; each zone is routed with nearest-neighbor, then improved with 2-opt. At 8 minutes and 4 trucks the plan has 176 bins and reduces the distance from 32.08 km to 29.01 km; at 0 minutes, 171 bins and 31.11 km to 28.85 km.

## 5. API

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Models, data and photo link status |
| `GET /api/bins` | The 304 bin ids |
| `GET /api/plan?horizon=8&trucks=4` | The full pipeline: forecast, selection, waste types, routes |
| `GET /api/bin/<bin_id>?horizon=8` | One bin through the three agents |
| `GET /api/photo/<bin_id>` | The bin's photo (dataset photo, or your uploaded one) |
| `POST /api/classify` | Classify an image (form field `image` or `image_url`); optional `bin_id` assigns the result to a bin |
| `DELETE /api/bin/<bin_id>/photo` | Go back to the bin's dataset photo |
| `GET /api/chat/status` | Is Ollama running, and which models are installed |
| `POST /api/chat` | Ask the assistant (JSON: `message`, `history`, `model`, `horizon`, `trucks`); the answer streams back as JSON lines |

## 6. Data and interpretation notes

- **Bin positions are simulated.** The dataset has truck GPS points, not bin locations. Each bin gets one fixed random position in a square of about 2.6 km around the mean GPS point (seed 42, bins in sorted order), as in the integration notebook. Distances are straight lines, not road distances, so they are illustrations.
- **The CNN works on a different kind of photo than it was trained on.** It was trained on photos of single items (the Garbage Classification dataset). The bin photos show whole containers on the street, so its answers on them can be wrong. Treat them as a demonstration of the pipeline, and check the answers flagged for review.
- The CNN expects 224x224 RGB images; the saved model rescales the pixels itself, so the server passes values from 0 to 255. Class order is alphabetical (cardboard, glass, metal, paper, plastic, trash), as `image_dataset_from_directory` gives.
- The prediction horizon counts minutes after the latest dataset timestamp (08:30). The time to full is only estimated for bins that are filling (slope above 0.05 points per minute).
- The decision trees were trained on simulated data with two clear groups, so their accuracy is not evidence that they would work on real bins.

## 7. GitHub

```bash
git init
git add .
git commit -m "Add EcoSmart waste management app"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

GitHub blocks files above 100 MB; the CNN is about 23 MB and the joblib file is small. The `cache/` folder is ignored by git. Check the licence of the datasets and models before publishing them.

## 8. Troubleshooting

- **Status says "Check models" or a yellow warning shows:** read the message. It names the missing file or the import error.
- **TensorFlow import error:** use Python 3.11 (64-bit) and reinstall the requirements in a fresh virtual environment. Without TensorFlow, Agents 1 and 2 still work and the plan shows no waste types.
- **The CNN fails to load with a Keras error:** the model was saved with Keras 3.13.2, which `requirements.txt` already installs. Check that `pip list` shows that version.
- **Wrong class names:** fix `CLASS_NAMES` in `app.py` with the order printed as `class_names` in the CNN notebook.
- **`InconsistentVersionWarning`:** keep scikit-learn at 1.6.1, the version recorded in the model bundle.
- **To read all photos again:** delete the `cache/` folder.

## 9. Assistant (chat with a local Llama model)

The **Assistant** page is a chat with a language model that runs on your own computer through [Ollama](https://ollama.com). Nothing is sent to the internet and no account or key is needed.

**Set it up once**
1. Install Ollama from https://ollama.com and keep it running (on Windows it starts with the system tray icon).
2. In a terminal run: `ollama pull llama3.2:3b` (about 2 GB; a good size for a laptop without a GPU). A bigger model such as `llama3.1:8b` answers better but is slower.
3. Open the Assistant page. It shows "Ollama online" and lists the installed models; pick one in the list.

If Ollama is not running, the page says so and shows these steps; the rest of the application is not affected. To use another address or a default model, set `OLLAMA_URL` (default `http://127.0.0.1:11434`) and `OLLAMA_MODEL` before starting the app.

**How the answers are grounded.** The model is not left to guess. Each question is sent together with a short description of the project and the live facts of the application: the plan for the horizon and number of trucks set on the Collection plan page (bins collected, distances, each truck's load, bins collected early) and the counts for several horizons. Details are added when the question mentions them: a bin id (for example BIN_009, with its forecast, decisions, waste type and route), a truck number (its stops), hazard bins, or low-confidence CNN answers. The model is told to use only this context and to say when it does not know. Waste types appear in the context once the Collection plan has been built, because that is when Agent 3 reads the photos.

**Limits.** A small local model can still make mistakes or ignore the instructions, so check important numbers on the other pages. It sees the plan settings of the Collection plan page, not the other pages' inputs. Answers can take several seconds on a computer without a GPU; they appear word by word.
