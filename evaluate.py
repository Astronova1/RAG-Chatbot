from evual_data import GOLDEN_DATASET
from retriver import Reciprocal_Rank_Fusion, doc_embedding, chunks#, top_results

hit = 0

for data in GOLDEN_DATASET:
    if data["expected_answer"] == "I don't have enough information in the document to answer that":
        continue
    #results = search(data["question"], doc_embedding, chunks, top_k=3)
    results = Reciprocal_Rank_Fusion(data["question"], top_k=30)
    #retrieved_text = " " . join([results[0][2], results[1][2], results[2][2]])
    retrieved_text = "\n\n " . join([chunks_text for _, _, chunks_text in results])
    if data["expected_answer"] in retrieved_text:
        hit += 1
    else:
        print(f"Question: {data['question']}")
        print(f"Expected Answer: {data['expected_answer']}")
        print(f"Retrieved Text: {retrieved_text}")
        print("----")

hit_rate = hit / len(GOLDEN_DATASET)
print(f"Hit Rate: {hit_rate:.2%}")