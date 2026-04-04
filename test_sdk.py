from inference_sdk import InferenceHTTPClient
import inspect

# List all methods with 'infer' in name
methods = [m for m in dir(InferenceHTTPClient) if not m.startswith('_')]
print("All public methods:")
for m in methods:
    print(f"  {m}")

print("\n--- infer() signature ---")
print(inspect.signature(InferenceHTTPClient.infer))

# Check for ocr or lmm methods
for name in ['ocr_image', 'infer_from_api', 'infer_lmm', 'prompt_cogvlm', 'run_workflow']:
    if hasattr(InferenceHTTPClient, name):
        print(f"\n--- {name}() signature ---")
        print(inspect.signature(getattr(InferenceHTTPClient, name)))
