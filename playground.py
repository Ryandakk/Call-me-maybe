from llm_sdk import Small_LLM_Model

model = Small_LLM_Model()

ids = model.encode("this is a test prompt").[0].tolist()
print ("Token IDS" ids)

for _ in range(10):
    logits = model.get_logits_from_input_ids(ids)
    best_id = logits.index(max(logits))
    ids.append(best_id)
    print(repr(model.decode([best_id])))
print("full text" model.decode(ids))