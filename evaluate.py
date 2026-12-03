from evual_data import DATA_SET
from retriver import  search, doc_embedding, chunks#, top_results

hit = 0

for data in DATA_SET:
    if data["expected_answer"] == "I don't have enough information in the document to answer that":
        continue
    results = search(data["question"], doc_embedding, chunks, top_k=3)
    retrieved_text = " " . join([results[0][2], results[1][2], results[2][2]])
    if data["expected_answer"] in retrieved_text:
        hit += 1
    else:
        print(f"Question: {data['question']}")
        print(f"Expected Answer: {data['expected_answer']}")
        print(f"Retrieved Text: {retrieved_text}")
        print("----")

hit_rate = hit / len(DATA_SET)
print(f"Hit Rate: {hit_rate:.2%}")