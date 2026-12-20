"""fetch_data.py [DIR]: download the public problem sets the evaluation reads (about 140 MB; sources: OpenAI human-eval and grade-school-math on GitHub, Google's MBPP on GitHub,
HuggingFaceH4/MATH-500 and LiveCodeBench's code_generation_lite test6 on Hugging Face).  The LiveCodeBench private tests are plain strings inside a pickle: evalrun.py reads
them with an unpickler that refuses every class, so nothing in the file can run."""
import gzip, os, shutil, sys, urllib.request
DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DIR, exist_ok=True)
FILES = [("HumanEval.jsonl", "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz", True),
         ("mbpp.jsonl", "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl", False),
         ("gsm8k_test.jsonl", "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl", False),
         ("math500.jsonl", "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl", False),
         ("lcb_test6.jsonl", "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/test6.jsonl", False)]
for name, url, gz in FILES:
    path = os.path.join(DIR, name)
    if os.path.exists(path):
        print("have", name); continue
    print("fetching", name)
    with urllib.request.urlopen(url, timeout=300) as r, open(path + ".part", "wb") as out:
        shutil.copyfileobj(gzip.GzipFile(fileobj=r) if gz else r, out)
    os.replace(path + ".part", path)
