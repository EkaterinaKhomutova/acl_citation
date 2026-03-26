import os

DATA_DIR = "data"
INPUT_FILE = os.path.join(DATA_DIR, "clean_acl_related_work_data.tsv")
INTENT_FILE = os.path.join(DATA_DIR, "intentions.tsv")
EXAMPLE_FILE = os.path.join(DATA_DIR, "clean_acl_rw_example_sentences.tsv")

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
DEVICE = "mps"
DTYPE = "float16"

MAX_NEW_TOKENS = 100
TEMPERATURE = 0.7
TOP_P = 0.9
BATCH_SIZE = 1               

EXP_TYPES = {
    "with_intent_example": {
        "use_intent": True,
        "use_example": True,
        "output_file": os.path.join(OUTPUT_DIR, "with_intent_example.tsv")
    },
    "baseline_no_intent": {
        "use_intent": False,
        "use_example": True,
        "output_file": os.path.join(OUTPUT_DIR, "baseline_no_intent.tsv")
    }
}