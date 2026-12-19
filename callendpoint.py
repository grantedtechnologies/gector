import requests

url = "https://gector-production.up.railway.app/fix_grammar"
data = {
    "text": "He go to school at morning."
}
response = requests.post(url, json=data)
print(response.json()["corrected_text"])