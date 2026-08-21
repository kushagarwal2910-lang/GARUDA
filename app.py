"""
GARUDA — Dual-Engine Geospatial Intelligence System
====================================================
Engines:  Google Earth Engine (GEE)  |  Microsoft Planetary Computer STAC + Prithvi-EO
Runtime:  Terminal / Google Colab    |  No Gradio / No Streamlit
LLM:      groq:openai/gpt-oss-120b  |  All nodes
"""

# ── Stdlib & env ──────────────────────────────────────────────────────────────
import os
import json
import datetime
import warnings
from typing import TypedDict, Dict, Any, Optional

import numpy as np
from dotenv import load_dotenv

# ── LangChain / LangGraph ────────────────────────────────────────────────────
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END, START

# ── Earth Engine (initialised once) ──────────────────────────────────────────
import ee

try:
    ee.Initialize(project="moltbot-chat-485902")
except Exception:
    try:
        ee.Authenticate()
        ee.Initialize(project="moltbot-chat-485902")
    except Exception as _e:
        print(f"⚠️  GEE init warning (non-fatal): {_e}")

# ── STAC / Rasterio (always available) ───────────────────────────────────────
import pystac_client
import planetary_computer
import rasterio
from rasterio.windows import from_bounds

# ── Prithvi Lazy-Loader (weights downloaded ONLY when first called) ──────────
_PRITHVI_MODEL = None
_PRITHVI_PROCESSOR = None

warnings.filterwarnings("ignore")
load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY", "")

LLM_MODEL = "groq:openai/gpt-oss-120b"


def _load_prithvi():
    """Lazy-load Prithvi-EO-2.0-300M. Downloads weights only on first call."""
    global _PRITHVI_MODEL, _PRITHVI_PROCESSOR
    if _PRITHVI_MODEL is None:
        print("  🧠 Downloading Prithvi-EO-2.0-300M weights (first time only)...")
        import torch
        from terratorch.registry import BACKBONE_REGISTRY

        # TerraTorch uses internal registry keys, not Hugging Face hub paths. 
        _PRITHVI_MODEL = BACKBONE_REGISTRY.build("prithvi_eo_v2_300", pretrained=True)
        _PRITHVI_MODEL.eval()
        _PRITHVI_PROCESSOR = None # Prithvi 2.0 takes raw tensors directly
        print("  ✅ Prithvi model loaded via TerraTorch.")
    return _PRITHVI_MODEL, _PRITHVI_PROCESSOR


# ═══════════════════════════════════════════════════════════════════════════════
# 1.  UNIFIED STATE
# ═══════════════════════════════════════════════════════════════════════════════

class GlobalAgentState(TypedDict):
    query: str                              # original user input
    engine: str                             # "gee" | "stac"  — set by master_router
    json_query: Optional[Dict[str, Any]]    # parsed query params
    generated_code: str                     # GEE python code (GEE path)
    gee_raw_data: Optional[Dict[str, Any]]  # GEE sandbox output
    stac_raw_data: Optional[Dict[str, Any]] # STAC pipeline output
    statistics_result: Optional[Dict[str, Any]]  # converged summary
    final_report: str                       # financial persona output
    error_feedback: Optional[str]           # error string for retry
    retry_count: int                        # max 3
    failed_over: bool                       # GEE → STAC failover flag


# ═══════════════════════════════════════════════════════════════════════════════
# 2.  MASTER ROUTER
# ═══════════════════════════════════════════════════════════════════════════════

def master_router(state: GlobalAgentState) -> GlobalAgentState:
    """LLM-based classifier that decides GEE vs STAC engine."""
    print("\n🔀 master_router loaded...")
    llm = init_chat_model(LLM_MODEL, temperature=0)

    system_prompt = """You are the Master Router for a Dual-Engine Geospatial Intelligence System.

ENGINES:
1. GEE  — Google Earth Engine. Best for: scalar math, vegetation indices (NDVI, EVI),
   land surface temperature (LST), greenhouse gases (NO2, CH4), weather/climate data,
   crop yield estimation, commodity risk analysis, time-series statistics.
2. STAC — Microsoft Planetary Computer + Prithvi Foundation Model. Best for:
   computer vision tasks, SAR imagery, flood mapping, land-use/land-cover change detection,
   EUDR supply-chain deforestation compliance, urban expansion monitoring, disaster damage
   assessment, any task requiring deep vision or pixel-level classification.

RULES:
- Output ONLY the word "gee" or "stac" in lowercase. No explanation.
- If ambiguous, prefer "gee" (it is faster and cheaper).
"""
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=state["query"]),
    ]
    engine = llm.invoke(messages).content.strip().lower()
    # Sanitise — accept only valid values
    state["engine"] = engine if engine in ("gee", "stac") else "gee"
    print(f"  ➤ Engine selected: {state['engine'].upper()}")
    return state


def route_after_master(state: GlobalAgentState) -> str:
    """Conditional edge after master_router."""
    return "query_enhancer" if state["engine"] == "gee" else "stac_query_enhancer"


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  GEE PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def query_enhancer(state: GlobalAgentState) -> GlobalAgentState:
    """Parses natural language into strict JSON parameters for GEE."""
    print("  📝 query_enhancer loaded...")
    llm = init_chat_model(LLM_MODEL, temperature=0)
    current_date = datetime.datetime.now().strftime("%Y-%m-%d")

    system_prompt = f"""You are the Master Routing & Query Enhancement Supervisor for a Planetary-Scale Geospatial AI.
Your job is to translate messy, natural language user queries into a strict, programmatic JSON payload. You do NOT write Google Earth Engine (GEE) code. CURRENT DATE: {current_date}

INSTRUCTIONS:
1. Extract the geographic location and convert it into a GeoJSON-compliant Bounding Box: [min_longitude, min_latitude, max_longitude, max_latitude].
2. Extract the temporal range. Calculate the exact dates based on the CURRENT DATE provided above. Format: YYYY-MM-DD.
3. Identify the primary environmental metric (e.g., NDVI for vegetation, NDWI for water, LST for heat, NO2 for greenhouse gases).
4. Identify if the user wants to predict the future (e.g., "predict", "forecast", "next 2 years"). Set `requires_forecasting` to true.
5. Identify the aggregation interval. If `requires_forecasting` is true, or if the user asks for a "trend", set `aggregation_interval` to "monthly". Otherwise, set it to "composite".

DATASET SELECTION (CRITICAL):
You must select the `dataset_hint` STRICTLY from this list:
- Vegetation/Optical (10m): "COPERNICUS/S2_SR_HARMONIZED"
- Surface Temperature (30m): "LANDSAT/LC09/C02/T1_L2"
- Greenhouse Gases (NO2, CH4): "COPERNICUS/S5P/NRTI/L3_NO2" or "COPERNICUS/S5P/OFFL/L3_CH4"
- Daily Weather/Climate: "ECMWF/ERA5_LAND/MONTHLY_AGGR"

HANDLING ERRORS (Feedback Loop):
If you receive an "error_feedback" string in the prompt from a previous failed GEE attempt, you must adjust the bounding box or widen the date range.

OUTPUT FORMAT:
You must return ONLY a raw JSON object. Do not include markdown formatting.
{{
  "location_name": "String",
  "bounding_box": [0.0, 0.0, 0.0, 0.0],
  "date_ranges": [
    {{
      "label": "descriptive label, e.g. '2020' or 'last 5 years'",
      "start": "YYYY-MM-DD",
      "end": "YYYY-MM-DD"
    }}
  ],
  "primary_metric": "String",
  "dataset_hint": "String",
  "aggregation_interval": "String",
  "requires_forecasting": false,
  "forecast_horizon_months": 0,
  "cloud_cover_filter_percentage": 10
}}"""

    user_input = state["query"]
    if state.get("error_feedback"):
        user_input += f"\n\nPREVIOUS ERROR TO FIX: {state['error_feedback']}"

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_input),
    ]
    state["json_query"] = llm.invoke(messages).content
    if "retry_count" not in state or state["retry_count"] is None:
        state["retry_count"] = 0
    return state


def coder_tool(state: GlobalAgentState) -> GlobalAgentState:
    """Generates GEE Python code based on the JSON payload."""
    print("  💻 coder_tool loaded...")
    llm_code = init_chat_model(LLM_MODEL, temperature=0)

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         """You are an Elite Google Earth Engine (GEE) Python Data Engineer.
Your only job is to take a JSON configuration and write a flawless Python script using the `earthengine-api`.

STRICT OUTPUT RULES:
1. You must output ONLY raw, executable Python code.
2. DO NOT wrap the code in markdown blocks (e.g., do not use ```python or ```).
3. DO NOT include any conversational text, explanations, or comments.
4. Your code will be executed directly via `exec()`.

GEE CODING RULES (CRITICAL):
1. Always start with `import ee`. Do NOT call `ee.Initialize()`.
2. You must strictly use the dataset, bounding box, and dates provided in the input JSON.
3. NEVER use native Python `for` loops or `if/else` statements on Earth Engine objects. You must use `ee.ImageCollection.map()` and `ee.Algorithms.If()`.
4. If `aggregation_interval` is "monthly", you must map over months to create a time-series array. If it is "composite", reduce the collection to a single mean image.
5. You must extract the final numerical data using `.getInfo()` ONLY at the very end of the script.
6. CRITICAL MEMORY LIMIT: When calling `.reduceRegion()`, you MUST set `scale=1000` and `maxPixels=1e13` to prevent memory limit errors on massive regions.
7. You MUST assign the final output to a dictionary variable named EXACTLY `gee_output_data`.
8. Landsat 9 Thermal Calibration: If using LANDSAT LST (LANDSAT/LC09/C02/T1_L2): You MUST calibrate Band 'ST_B10' to Celsius. Formula: img.select('ST_B10').multiply(0.00341802).add(149.0).subtract(273.15).
9. Sentinel-5P NO2 Filtering: If using Sentinel-5P NO2 (COPERNICUS/S5P/NRTI/L3_NO2): Use band 'tropospheric_NO2_column_number_density'. You MUST filter clouds using img.select('cloud_fraction').lt(0.3).
10. Date Handling: NEVER use native Python datetime methods (like .month). Use GEE server-side methods like ee.Date().
11. The input JSON may contain a "date_ranges" array with multiple date periods. You must process each date range separately and include all results in `gee_output_data`.
"""),
        ("human", "Here is the routing JSON. Write the GEE code now:\n{json_query}"),
    ])

    chain = prompt | llm_code
    response = chain.invoke({"json_query": state["json_query"]})
    raw_code = response.content
    if raw_code.startswith("```python"):
        raw_code = raw_code.replace("```python", "").replace("```", "").strip()
    elif raw_code.startswith("```"):
        raw_code = raw_code.replace("```", "").strip()
    state["generated_code"] = raw_code
    return state


def gee_sandbox_tool(state: GlobalAgentState) -> GlobalAgentState:
    """Executes the generated GEE Python code safely."""
    print("  🧪 gee_sandbox_tool loaded...")
    state["retry_count"] = (state.get("retry_count") or 0) + 1

    if state["retry_count"] > 3:
        state["error_feedback"] = "MAX_RETRIES_REACHED"
        state["gee_raw_data"] = None
        return state

    try:
        ee.Initialize(project="moltbot-chat-485902")
    except Exception:
        pass

    code = state["generated_code"]
    
    print("\n--- 🤖 GEE SCRIPT GENERATED BY LLM ---")
    print(code)
    print("--------------------------------------\n")
    
    exec_globals = {"ee": ee}

    try:
        exec(code, exec_globals)
        if "gee_output_data" in exec_globals:
            raw_val = exec_globals["gee_output_data"]
            
            # Smart null checker: recursively check if ANY real value exists
            def _has_real_data(obj):
                """Returns True if obj contains at least one non-None numeric value."""
                if isinstance(obj, (int, float)):
                    return True
                if isinstance(obj, dict):
                    return any(_has_real_data(v) for v in obj.values())
                if isinstance(obj, (list, tuple)):
                    return any(_has_real_data(v) for v in obj)
                return False

            if not raw_val or not _has_real_data(raw_val):
                state["error_feedback"] = (
                    "GEE returned null data. The location might have 100%% cloud cover "
                    "for this date. Widen the date range."
                )
                state["gee_raw_data"] = None
                print(f"  ⚠️ GEE output was null: {raw_val}")
            else:
                state["gee_raw_data"] = raw_val
                state["error_feedback"] = None
                print(f"  ✅ GEE data received: {raw_val}")
        else:
            state["error_feedback"] = (
                "Code executed successfully, but variable 'gee_output_data' was not found."
            )
    except Exception as e:
        state["error_feedback"] = f"GEE Execution Error: {str(e)}"
        state["gee_raw_data"] = None
        print(f"  🚨 GEE ERROR: {e}")

    return state


def decide_after_gee_sandbox(state: GlobalAgentState) -> str:
    """Conditional edge after GEE sandbox: success → stats, retry → query_enhancer, failover → STAC."""
    if state.get("error_feedback") is None:
        # Success
        print("  ✅ GEE success → statistics_model")
        return "statistics_model"
    elif state.get("error_feedback") == "MAX_RETRIES_REACHED":
        # Deterministic failover to STAC
        print("  ⚡ GEE max retries → FAILOVER to STAC")
        state["failed_over"] = True
        return "stac_query_enhancer"
    else:
        # Retry
        print(f"  🔄 GEE retry #{state['retry_count']}")
        return "query_enhancer"


# ═══════════════════════════════════════════════════════════════════════════════
# 4.  STAC / PRITHVI  PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def stac_query_enhancer(state: GlobalAgentState) -> GlobalAgentState:
    """LLM node that parses user query into STAC-compatible search parameters."""
    print("  📝 stac_query_enhancer loaded...")
    llm = init_chat_model(LLM_MODEL, temperature=0)
    current_date = datetime.datetime.now().strftime("%Y-%m-%d")

    system_prompt = f"""You are a STAC Query Engineer for Microsoft Planetary Computer.
CURRENT DATE: {current_date}

INSTRUCTIONS:
1. Extract the geographic bounding box: [min_lon, min_lat, max_lon, max_lat].
2. Extract the temporal range as ISO 8601 interval: "YYYY-MM-DD/YYYY-MM-DD".
3. Select the best collection from:
   - Optical / Vegetation: "sentinel-2-l2a"
   - SAR / Flood / Radar: "sentinel-1-rtc" (IMPORTANT: always use sentinel-1-rtc, NOT sentinel-1-grd)
   - Thermal / Land: "landsat-c2-l2"
4. Identify the task type: "classification", "change_detection", "flood_mapping", "vegetation_index", or "general".

OUTPUT FORMAT — raw JSON only, no markdown:
{{
  "location_name": "String",
  "bounding_box": [0.0, 0.0, 0.0, 0.0],
  "datetime_range": "YYYY-MM-DD/YYYY-MM-DD",
  "collection": "String",
  "task_type": "String",
  "bands": ["B04", "B03", "B02", "B08", "B05", "B06"]
}}"""

    user_input = state["query"]
    if state.get("failed_over") and state.get("error_feedback"):
        user_input += (
            f"\n\nNOTE: This query originally went to Google Earth Engine but failed "
            f"after max retries. Reason: {state.get('error_feedback')}. "
            f"Please process it via STAC."
        )

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_input),
    ]
    raw = llm.invoke(messages).content.strip()
    # parse JSON out of potential markdown wrapping
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    try:
        state["json_query"] = json.loads(raw)
    except json.JSONDecodeError:
        state["json_query"] = {"raw_response": raw, "error": "Failed to parse STAC JSON"}

    return state


def microsoft_stac_api(state: GlobalAgentState) -> GlobalAgentState:
    """
    Searches Microsoft Planetary Computer STAC catalogue and
    extracts a windowed numpy array using rasterio (safe, no OOM).
    """
    print("  🌐 microsoft_stac_api loaded...")

    jq = state.get("json_query", {})
    if isinstance(jq, str):
        try:
            jq = json.loads(jq)
        except json.JSONDecodeError:
            state["stac_raw_data"] = {"error": "Invalid STAC JSON query"}
            return state

    bbox = jq.get("bounding_box", [0, 0, 0, 0])
    dt_range = jq.get("datetime_range", "2024-01-01/2024-12-31")
    collection = jq.get("collection", "sentinel-2-l2a")
    bands = jq.get("bands", ["B04", "B03", "B02", "B08", "B05", "B06"])

    try:
        catalog = pystac_client.Client.open(
            "https://planetarycomputer.microsoft.com/api/stac/v1",
            modifier=planetary_computer.sign_inplace,
        )

        search = catalog.search(
            collections=[collection],
            bbox=bbox,
            datetime=dt_range,
            max_items=5,
        )
        items = list(search.items())

        if not items:
            print(f"  ⚠️ STAC Warning: No items found for {collection} at {bbox}")
            state["stac_raw_data"] = {
                "error": "No STAC items found for the query.",
            }
            return state

        item = items[0]  # Best match (most recent or highest score)
        signed_item = planetary_computer.sign(item)

        # ── Smart band discovery ──────────────────────────────────────────
        # List all raster-type assets in the STAC item
        SKIP_ASSETS = {"thumbnail", "preview", "tilejson", "rendered_preview",
                       "visual", "info", "metadata", "inspire-metadata",
                       "product-metadata", "safe-manifest"}
        all_asset_keys = [
            k for k, v in signed_item.assets.items()
            if k.lower() not in SKIP_ASSETS
            and v.media_type is not None
            and ("tiff" in (v.media_type or "").lower()
                 or "image" in (v.media_type or "").lower()
                 or "geotiff" in (v.media_type or "").lower())
        ]
        # If media_type filter found nothing, include any asset with .tif in href
        if not all_asset_keys:
            all_asset_keys = [
                k for k in signed_item.assets
                if k.lower() not in SKIP_ASSETS
                and ".tif" in signed_item.assets[k].href.lower()
            ]
        print(f"  📦 STAC item {item.id} — raster assets found: {all_asset_keys}")

        # Try LLM-suggested bands first, then fall back to auto-discovered
        bands_to_try = []
        for b in bands:
            if b in signed_item.assets:
                bands_to_try.append(b)
        if not bands_to_try:
            print(f"  ⚠️ LLM bands {bands} not in assets. Auto-discovering...")
            bands_to_try = all_asset_keys[:6]  # Take up to 6 raster bands
        print(f"  🎯 Bands to read: {bands_to_try}")

        # ── Windowed reading with rasterio ────────────────────────────────
        from rasterio.warp import transform_bounds as rio_transform_bounds
        band_arrays = []
        available_bands = []

        for band_name in bands_to_try:
            asset_href = signed_item.assets[band_name].href
            try:
                with rasterio.open(asset_href) as src:
                    print(f"    📂 Band {band_name}: CRS={src.crs}, "
                          f"size={src.width}x{src.height}")
                    
                    import cv2
                    
                    if src.crs is not None:
                        # ── Georeferenced raster: window by coordinates ───
                        native_bbox = rio_transform_bounds(
                            "EPSG:4326", src.crs,
                            bbox[0], bbox[1], bbox[2], bbox[3],
                        )
                        rb = src.bounds
                        clipped = (
                            max(native_bbox[0], rb.left),
                            max(native_bbox[1], rb.bottom),
                            min(native_bbox[2], rb.right),
                            min(native_bbox[3], rb.top),
                        )
                        if clipped[0] >= clipped[2] or clipped[1] >= clipped[3]:
                            print(f"    ⚠️ Band {band_name}: bbox does not overlap raster")
                            continue
                        window = from_bounds(*clipped, transform=src.transform)
                        data = src.read(1, window=window)
                    else:
                        # ── No CRS (raw pixel grid): read a center crop ───
                        print(f"    ⚠️ Band {band_name}: No CRS — reading center crop")
                        h, w = src.height, src.width
                        crop_size = min(h, w, 1024)
                        row_off = (h - crop_size) // 2
                        col_off = (w - crop_size) // 2
                        window = rasterio.windows.Window(col_off, row_off, crop_size, crop_size)
                        data = src.read(1, window=window)

                    if data.size == 0:
                        print(f"    ⚠️ Band {band_name}: empty window")
                        continue
                    
                    data_resized = cv2.resize(
                        data.astype(np.float32), 
                        (224, 224), 
                        interpolation=cv2.INTER_LINEAR
                    )
                    band_arrays.append(data_resized)
                    available_bands.append(band_name)
                    print(f"    ✅ Band {band_name}: shape={data.shape}, "
                          f"mean={np.nanmean(data):.4f}")
            except Exception as band_err:
                print(f"    ⚠️ Band {band_name} read error: {band_err}")

        if not band_arrays:
            state["stac_raw_data"] = {
                "error": "Could not read any bands from the STAC item.",
                "item_id": item.id,
                "assets_available": all_asset_keys,
            }
            return state

        # Pad to exactly 6 bands if fewer available
        while len(band_arrays) < 6:
            band_arrays.append(np.zeros((224, 224), dtype=np.float32))
            available_bands.append("PAD")

        stacked = np.stack(band_arrays[:6], axis=0)  # (6, 224, 224)

        # Compute basic statistics per band
        band_stats = {}
        for i, bname in enumerate(available_bands[:6]):
            arr = band_arrays[i] if i < len(band_arrays) else np.zeros((224, 224))
            if bname != "PAD":
                band_stats[bname] = {
                    "mean": float(np.nanmean(arr)),
                    "std": float(np.nanstd(arr)),
                    "min": float(np.nanmin(arr)),
                    "max": float(np.nanmax(arr)),
                }

        state["stac_raw_data"] = {
            "source": "Microsoft Planetary Computer",
            "collection": collection,
            "item_id": item.id,
            "item_datetime": str(item.datetime),
            "bbox_used": bbox,
            "bands_read": available_bands[:6],
            "tensor_shape": list(stacked.shape),
            "band_statistics": band_stats,
            "_tensor": stacked,  # pass numpy array for Prithvi
        }
        print(f"  ✅ STAC data acquired: {stacked.shape} from {item.id}")

    except Exception as e:
        state["stac_raw_data"] = {"error": f"STAC API Error: {str(e)}"}
        print(f"  🚨 STAC ERROR: {e}")

    return state


def prithvi_engine(state: GlobalAgentState) -> GlobalAgentState:
    """
    Runs IBM/NASA Prithvi-EO-2.0-300M inference on the STAC tensor.
    Input shape: (1, 6, 1, 224, 224).
    """
    print("  🧠 prithvi_engine loaded...")

    stac_data = state.get("stac_raw_data") or {}
    if stac_data.get("error") or "_tensor" not in stac_data:
        print("  ⚠️  No valid tensor for Prithvi — passing through with STAC stats only.")
        return state

    try:
        import torch

        model, processor = _load_prithvi()
        tensor_np = stac_data["_tensor"]  # (6, 224, 224)

        # Ensure pixel arrays are safely padded/sliced to exactly 6 channels and resized to 224x224
        if tensor_np.shape != (6, 224, 224):
            pad_ch = max(0, 6 - tensor_np.shape[0])
            if pad_ch > 0:
                pad_arr = np.zeros((pad_ch, 224, 224), dtype=np.float32)
                tensor_np = np.concatenate([tensor_np, pad_arr], axis=0)
            tensor_np = tensor_np[:6, :224, :224]

        # Ensure the input tensor to Prithvi is strictly formatted as a 5-Dimensional PyTorch tensor
        # Shape: (Batch_Size=1, Channels=6, Time_Frames=1, Height=224, Width=224)
        tensor_5d = torch.tensor(
            tensor_np, dtype=torch.float32
        ).view(1, 6, 1, 224, 224)

        print(f"  📐 Prithvi input tensor: {tensor_5d.shape}")

        with torch.no_grad():
            outputs = model(tensor_5d)

        # Extract the final layer's feature map from the TerraTorch tuple
        if isinstance(outputs, (list, tuple)):
            features = outputs[-1]
        elif hasattr(outputs, "last_hidden_state"):
            features = outputs.last_hidden_state
        else:
            features = outputs

        mean_features = features.flatten().cpu().numpy().tolist()
        feature_np = features.cpu().numpy()
        stac_data["prithvi_embedding_shape"] = list(feature_np.shape)
        stac_data["prithvi_embedding_mean"] = float(np.mean(feature_np))
        stac_data["prithvi_embedding_std"] = float(np.std(feature_np))
        stac_data["prithvi_status"] = "success"

        # Clean up non-serializable tensor before passing to LLM
        del stac_data["_tensor"]
        state["stac_raw_data"] = stac_data
        print(f"  ✅ Prithvi inference complete. Embedding shape: {feature_np.shape}")

    except Exception as e:
        stac_data["prithvi_status"] = f"error: {str(e)}"
        if "_tensor" in stac_data:
            del stac_data["_tensor"]
        state["stac_raw_data"] = stac_data
        print(f"  🚨 Prithvi ERROR: {e}")

    return state


# ═══════════════════════════════════════════════════════════════════════════════
# 5.  CONVERGENCE — statistics_model
# ═══════════════════════════════════════════════════════════════════════════════

def statistics_model(state: GlobalAgentState) -> GlobalAgentState:
    """
    Convergence node that takes data from EITHER GEE or STAC and
    produces a standardised numerical summary.
    """
    print("  📊 statistics_model loaded...")

    summary = {
        "source_engine": state.get("engine", "unknown"),
        "failed_over": state.get("failed_over", False),
        "location_query": state.get("query", ""),
    }

    # ── GEE path ──────────────────────────────────────────────────────────
    gee_data = state.get("gee_raw_data")
    if gee_data and not isinstance(gee_data, type(None)):
        summary["gee_results"] = gee_data
        # Recursively extract all numeric values from any dict shape
        def _extract_numbers(obj):
            nums = []
            if isinstance(obj, (int, float)):
                nums.append(obj)
            elif isinstance(obj, dict):
                for v in obj.values():
                    nums.extend(_extract_numbers(v))
            elif isinstance(obj, (list, tuple)):
                for v in obj:
                    nums.extend(_extract_numbers(v))
            return nums
        
        numeric_vals = _extract_numbers(gee_data)
        if numeric_vals:
            summary["computed_stats"] = {
                "mean": float(np.mean(numeric_vals)),
                "min": float(np.min(numeric_vals)),
                "max": float(np.max(numeric_vals)),
                "std": float(np.std(numeric_vals)),
                "count": len(numeric_vals),
            }

    # ── STAC path ─────────────────────────────────────────────────────────
    stac_data = state.get("stac_raw_data")
    if stac_data and not stac_data.get("error"):
        # Remove numpy arrays before serialising
        clean_stac = {k: v for k, v in stac_data.items() if not isinstance(v, np.ndarray)}
        summary["stac_results"] = clean_stac
        band_stats = stac_data.get("band_statistics", {})
        if band_stats:
            all_means = [bs["mean"] for bs in band_stats.values() if "mean" in bs]
            if all_means:
                summary["computed_stats"] = {
                    "band_means": {k: v["mean"] for k, v in band_stats.items()},
                    "overall_mean": float(np.mean(all_means)),
                    "overall_std": float(np.std(all_means)),
                }

    state["statistics_result"] = summary
    return state


# ═══════════════════════════════════════════════════════════════════════════════
# 6.  OUTPUT ENHANCER — Objective Data Persona
# ═══════════════════════════════════════════════════════════════════════════════

_SCIENTIFIC_PERSONA = """You are an Objective Environmental Data Scientist.
Your only job is to translate raw satellite data statistics into a clear, factual, and neutral report.

RULES:

Base your statements STRICTLY on the numbers provided. Do not invent data.

Do NOT provide opinions, financial analysis, hedging strategies, or speculative business impacts.

Never mention internal system names (GEE, JSON, STAC, Python, LLMs).

Maintain a completely neutral, scientific tone.

STRUCTURE YOUR REPORT EXACTLY LIKE THIS:

🌍 Geospatial Context
(Briefly state the location, timeframe, and satellite dataset used based on the data)

� Data Findings
(List the exact numerical statistics retrieved, such as mean, min, max, standard deviation, using clear bullet points)

� Report Summary
(Provide a completely objective, natural language explanation of what the numbers physically mean. E.g., "An NDVI of 0.8 indicates dense vegetation, while -31,000 backscatter indicates a lack of radar return typical of smooth surfaces." Do not add speculative business consequences)
"""


def output_enhancer(state: GlobalAgentState) -> GlobalAgentState:
    """
    Translates converged statistics into a factual environmental report.
    """
    print("  � output_enhancer (Scientific Persona) loaded...")
    llm = init_chat_model(LLM_MODEL, temperature=0.1)

    stats = state.get("statistics_result", {})

    # If everything completely failed
    if not stats or (not stats.get("gee_results") and not stats.get("stac_results")):
        state["final_report"] = (
            "� Report Summary\n"
            "Unable to acquire satellite data for this query due to persistent cloud cover "
            "or data unavailability across both engines. Recommend re-querying with a "
            "wider date range or adjacent region."
        )
        return state

    # Clean stats for serialisation
    clean_stats = json.dumps(stats, indent=2, default=str)

    prompt = ChatPromptTemplate.from_messages([
        ("system", _SCIENTIFIC_PERSONA),
        ("human",
         "User Query: {query}\n\nConverged Satellite Intelligence Data:\n{stats_data}"),
    ])

    chain = prompt | llm
    response = chain.invoke({
        "query": state["query"],
        "stats_data": clean_stats,
    })

    state["final_report"] = response.content
    return state


# ═══════════════════════════════════════════════════════════════════════════════
# 7.  DAG CONSTRUCTION
# ═══════════════════════════════════════════════════════════════════════════════

graph = StateGraph(GlobalAgentState)

# ── Register nodes ────────────────────────────────────────────────────────────
graph.add_node("master_router", master_router)
graph.add_node("query_enhancer", query_enhancer)
graph.add_node("coder_tool", coder_tool)
graph.add_node("gee_sandbox_tool", gee_sandbox_tool)
graph.add_node("stac_query_enhancer", stac_query_enhancer)
graph.add_node("microsoft_stac_api", microsoft_stac_api)
graph.add_node("prithvi_engine", prithvi_engine)
graph.add_node("statistics_model", statistics_model)
graph.add_node("output_enhancer", output_enhancer)

# ── Edges ─────────────────────────────────────────────────────────────────────
# Entry
graph.add_edge(START, "master_router")

# Master router → conditional split
graph.add_conditional_edges(
    "master_router",
    route_after_master,
    {
        "query_enhancer": "query_enhancer",
        "stac_query_enhancer": "stac_query_enhancer",
    },
)

# GEE path
graph.add_edge("query_enhancer", "coder_tool")
graph.add_edge("coder_tool", "gee_sandbox_tool")
graph.add_conditional_edges(
    "gee_sandbox_tool",
    decide_after_gee_sandbox,
    {
        "statistics_model": "statistics_model",
        "query_enhancer": "query_enhancer",
        "stac_query_enhancer": "stac_query_enhancer",   # failover
    },
)

# STAC path
graph.add_edge("stac_query_enhancer", "microsoft_stac_api")
graph.add_edge("microsoft_stac_api", "prithvi_engine")
graph.add_edge("prithvi_engine", "statistics_model")

# Convergence
graph.add_edge("statistics_model", "output_enhancer")
graph.add_edge("output_enhancer", END)

# ── Compile ───────────────────────────────────────────────────────────────────
agent = graph.compile()


# ═══════════════════════════════════════════════════════════════════════════════
# 8.  TERMINAL EXECUTION LOOP
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 68)
    print("  🛰️  GARUDA — Dual-Engine Geospatial Intelligence System")
    print("  Engines: Google Earth Engine  |  Microsoft STAC + Prithvi-EO")
    print("  LLM:     groq:openai/gpt-oss-120b")
    print("=" * 68)

    while True:
        try:
            user_input = input("\n📡 Enter your geospatial query (or 'quit' to exit): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Session terminated.")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("👋 Shutting down GARUDA. Goodbye.")
            break

        print(f"\n{'─' * 68}")
        print(f"  Processing: {user_input}")
        print(f"{'─' * 68}")

        input_data: GlobalAgentState = {
            "query": user_input,
            "engine": "",
            "json_query": None,
            "generated_code": "",
            "gee_raw_data": None,
            "stac_raw_data": None,
            "statistics_result": None,
            "final_report": "",
            "error_feedback": None,
            "retry_count": 0,
            "failed_over": False,
        }

        try:
            result = agent.invoke(input_data)
            print(f"\n{'═' * 68}")
            print(result.get("final_report", "No report generated."))
            print(f"{'═' * 68}")
        except Exception as run_err:
            print(f"\n🚨 Pipeline Error: {run_err}")
            print("Please try a different query or check your API keys.")
