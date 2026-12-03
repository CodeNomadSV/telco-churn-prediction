from pathlib import Path
from urllib.request import urlopen

URL = (
    "https://raw.githubusercontent.com/IBM/watsonx-ai-samples/master/"
    "cpd4.5/data/customer_churn/WA_FnUseC_TelcoCustomerChurn.csv"
)

if __name__ == "__main__":
    destination = Path("data/telco.csv")
    with urlopen(URL, timeout=45) as response:
        data = response.read()
    if not data.startswith(b"customerID,") or b",Churn" not in data.splitlines()[0]:
        raise ValueError("The downloaded file is not the IBM Telco CSV.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
    print(destination)
