# preprocess_dataset.py
import pandas as pd
import json
from pathlib import Path
from typing import Dict, List, Any, Optional

DATA_PATH = Path("data/activities.csv")
OUT_PATH = Path("data/context_summary.json")

# Update these columns to match your CSV column names if different
COL_TIME = "Start time"       # timestamp column name
COL_LOCATION = "Location"
COL_TIME_OF_DAY = "Time of a day"   # Morning/Afternoon/Evening/Night if available
COL_OBJECT = "Object"
COL_POSTURE = "Posture"

def is_night_hour(hour):
    return hour >= 22 or hour < 6

# ADD THIS CLASS - DatasetPreprocessor
class DatasetPreprocessor:
    """
    Preprocess datasets for LLMe2e evaluation including UCI ADL and MARBLE datasets.
    """
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
    
    def load_processed_data(self, filename: str) -> List[Dict]:
        """
        Load preprocessed dataset files.
        
        Args:
            filename: Name of the processed data file
            
        Returns:
            List of processed window data
        """
        file_path = self.data_dir / filename
        if file_path.exists():
            try:
                with open(file_path, 'r') as f:
                    return json.load(f)
            except Exception as e:
                print(f"[Preprocess] Error loading {filename}: {e}")
        return []
    
    def process_activities_csv(self, csv_path: str = None) -> List[Dict]:
        """
        Process activities CSV into windowed format for evaluation.
        
        Args:
            csv_path: Path to activities CSV file
            
        Returns:
            List of window data with states2json format
        """
        if csv_path is None:
            csv_path = DATA_PATH
        
        if not Path(csv_path).exists():
            print(f"[Preprocess] CSV file not found: {csv_path}")
            return []
        
        try:
            df = pd.read_csv(csv_path)
            print(f"[Preprocess] Loaded {len(df)} rows from {csv_path}")
            print(f"[Preprocess] Columns: {list(df.columns)}")
            
            # Process into window format
            windows = []
            for idx, row in df.iterrows():
                window_data = self._row_to_window_data(row, f"window_{idx}")
                if window_data:
                    windows.append(window_data)
            
            print(f"[Preprocess] Created {len(windows)} evaluation windows")
            return windows
            
        except Exception as e:
            print(f"[Preprocess] Error processing CSV: {e}")
            return []
    
    def _row_to_window_data(self, row: pd.Series, window_id: str) -> Optional[Dict]:
        """
        Convert a single CSV row to window data format.
        """
        try:
            # Extract basic information
            location = str(row.get(COL_LOCATION, "unknown")).lower()
            posture = str(row.get(COL_POSTURE, "unknown")).lower()
            obj = str(row.get(COL_OBJECT, "unknown")).lower()
            time_of_day = str(row.get(COL_TIME_OF_DAY, "unknown")).lower()
            
            # Create states2json representation
            states2json = {}
            
            # Add location-based states
            if location != "unknown":
                states2json[f"PersonIn{location.title()}"] = [["08:00:00", "08:30:00"]]  # Sample time window
            
            # Add posture state
            if posture != "unknown":
                states2json[f"Person{posture.title()}"] = [["08:00:00", "08:30:00"]]
            
            # Add object interaction
            if obj != "unknown":
                states2json[f"Using{obj.title()}"] = [["08:00:00", "08:30:00"]]
            
            # Determine ground truth activity based on context
            ground_truth = self._infer_activity(location, posture, obj, time_of_day)
            
            return {
                "window_id": window_id,
                "states2json": states2json,
                "ground_truth": ground_truth,
                "location": location,
                "posture": posture,
                "object": obj,
                "time_of_day": time_of_day
            }
            
        except Exception as e:
            print(f"[Preprocess] Error converting row {window_id}: {e}")
            return None
    
    def _infer_activity(self, location: str, posture: str, obj: str, time_of_day: str) -> str:
        """
        Infer activity label from context features.
        """
        location = location.lower()
        posture = posture.lower()
        obj = obj.lower()
        
        # Activity inference logic
        if "kitchen" in location:
            return "cooking"
        elif "living" in location and "tv" in obj:
            return "watching_tv"
        elif "sitting" in posture and "reading" in obj:
            return "reading"
        elif "walking" in posture or "standing" in posture:
            return "walking"
        elif "sleeping" in posture or "bed" in location:
            return "sleeping"
        elif "door" in obj:
            return "entering_exiting"
        else:
            return "unknown"

# KEEP THE ORIGINAL MAIN FUNCTION
def create_sample_states2json_data() -> Dict:
    """
    Create sample window data for testing when no real data is available.
    """
    return {
        "window_id": "sample_window_1",
        "states2json": {
            "PersonMoving": [["10:00:00", "10:01:00"]],
            "LightKitchenOn": [["10:00:00", "10:05:00"]],
            "MicrowaveActive": [["10:02:00", "10:03:00"]]
        },
        "ground_truth": "cooking"
    }

def main():
    if not DATA_PATH.exists():
        print("Put your CSV at:", DATA_PATH)
        return

    df = pd.read_csv(DATA_PATH)

    # Normalize column names
    df.columns = [c.strip() for c in df.columns]
    
    # Print debug info
    print(f"Loaded {len(df)} rows")
    print(f"Columns: {list(df.columns)}")
    print(f"Unique locations: {df[COL_LOCATION].unique()}")

    # Ensure timestamp parsing
    if COL_TIME in df.columns:
        df[COL_TIME] = pd.to_datetime(df[COL_TIME], format='%I:%M:%S %p', errors="coerce")

    # Prepare summary dict
    summary = {
        "total_events": len(df),
        "locations": {},
        "door_night_pct": {},  # per-location percent of door events at night
        "posture_stats": {}    # per-location posture distributions
    }

    # FIX 1: Add the missing locations count
    location_counts = df[COL_LOCATION].value_counts().to_dict()
    # Convert to lowercase keys for consistency
    summary["locations"] = {str(k).lower(): v for k, v in location_counts.items()}

    # compute door/night percentages per location
    door_mask = df[COL_OBJECT].astype(str).str.lower().str.contains("door", na=False)
    door_df = df[door_mask].copy()
    if COL_TIME in df.columns:
        door_df["hour"] = door_df[COL_TIME].dt.hour

    for loc, sub in door_df.groupby(COL_LOCATION):
        total = len(sub)
        if total == 0:
            pct = 0.0
        else:
            if "hour" in sub.columns:
                night_cnt = sub[sub["hour"].apply(lambda h: is_night_hour(h) if pd.notnull(h) else False)].shape[0]
            else:
                # fallback to Time of a day column
                night_cnt = sub[sub[COL_TIME_OF_DAY].astype(str).str.lower().str.contains("night", na=False)].shape[0]
            pct = night_cnt / total
        summary["door_night_pct"][str(loc).lower()] = pct

    # posture stats
    for loc, sub in df.groupby(COL_LOCATION):
        posture_counts = sub[COL_POSTURE].fillna("unknown").astype(str).str.lower().value_counts(normalize=True).to_dict()
        summary["posture_stats"][str(loc).lower()] = posture_counts

    # basic overall heuristics
    summary["heuristics"] = {
        "door_night_threshold_require_confirm": 0.15,  # if door rarely used at night, require confirmation at night
        "thermostat_max_delta": 5.0,  # degrees Celsius without confirmation
    }

    OUT_PATH.parent.mkdir(exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(summary, f, indent=2)

    print("Wrote context summary to:", OUT_PATH)
    
    # Print summary for verification
    print(f"\nSummary:")
    print(f"Total events: {summary['total_events']}")
    print(f"Locations found: {len(summary['locations'])}")
    print(f"Location counts: {summary['locations']}")

if __name__ == "__main__":
    main()