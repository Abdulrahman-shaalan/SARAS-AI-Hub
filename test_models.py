import google.generativeai as genai
genai.configure(api_key="AQ.Ab8RN6JWtvNQeVUpmv1LRcePOD_Ltw2Mbf_7Vk02U6W_jjRi6g")
for m in genai.list_models():
    print(m.name)