# Build the evaluation
# In Stage 0b we tested on 5 questions and saw that 5 is too few to trust. Now we build a proper test on the Spider dev set: 1,034 questions over 20 real databases the model has never seen.

# We'll produce two things:
# An evaluation script that runs any model on Spider, executes its SQL and reports execution accuracy. We'll reuse this script in every later stage.
# The baseline score: how well Qwen3-0.6B does with no training at all. Every technique later (SFT, LoRA, DPO, GRPO…) has to beat this number to prove it helped.

# Download Spider
import hashlib, os, zipfile
from huggingface_hub import hf_hub_download

# This long code is the file's fingerprint, copied from the dataset's web page. We'll use it in a moment to check we got the exact right file.
EXPECTED_SHA = "00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b"
# On Hugging Face, go to the dataset called HAL-9001/spider-databases and download the file spider_data.zip
zip_path = hf_hub_download(repo_id="HAL-9001/spider-databases",
                           filename="spider_data.zip", repo_type="dataset")
sha = hashlib.sha256(open(zip_path, "rb").read()).hexdigest()
assert sha == EXPECTED_SHA, f"Checksum mismatch: {sha}"
# It reads the downloaded file and calculates its fingerprint, then compares it with the expected one. If they match, the file is exactly correct and it prints Checksum OK. If not (download broken, or file changed), assert stops the program with an error.
print("Checksum OK")
with zipfile.ZipFile(zip_path) as z:
    z.extractall("data")
print("Databases:", len(os.listdir("data/spider_data/database")))