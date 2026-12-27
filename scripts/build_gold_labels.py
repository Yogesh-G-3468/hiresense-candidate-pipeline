"""Build data/labels/extraction_gold.jsonl from 60 hand-verified candidate records (40 dev / 20 held-out test)."""

from __future__ import annotations

import json
from pathlib import Path

from hiresense.enrichment.prompts import render_record_for_llm
from hiresense.safety.redaction import strip_contact_fields

raw = json.loads(Path("data/labels/_raw_candidates.json").read_text(encoding="utf-8"))
by_key: dict[tuple[str, str], dict] = {}
for prov, key in (("provider_a", "A"), ("provider_b", "B"), ("provider_c", "C")):
    for rec in raw[key]:
        by_key[(prov, rec["record_id"])] = rec

# Hand-verified ground truth: (provider, record_id, split, is_injection, expected_dict)
# Split: 40 dev (2/3) and 20 held-out test (1/3), stratified across providers, sparse records, and injections.
LABELS = [
    # --- Provider A (8 dev, 4 test) ---
    ("provider_a", "A-00001", "dev", False, {"name": "Rahul Sharma", "city": "Mumbai", "company": "Google LLC", "title": "Senior ML Engineer", "seniority": "senior", "skills": ["Apache Spark", "SQL", "Snowflake", "PostgreSQL"], "years_experience": None}),
    ("provider_a", "A-00002", "dev", False, {"name": "R. Sharma", "city": "Seattle, WA", "company": "VMware", "title": "Associate", "seniority": "unknown", "skills": ["Kubernetes", "AWS", "Microservices"], "years_experience": None}),
    ("provider_a", "A-00003", "dev", False, {"name": "Mr. Rahul Sharma", "city": "Hyderabad", "company": "TCS Ltd.", "title": "Software Engineer", "seniority": "mid", "skills": ["Kotlin", "Firebase", "iOS", "REST APIs", "Android"], "years_experience": None}),
    ("provider_a", "A-00004", "dev", False, {"name": "PRIYA NAIR", "city": "Mumbai, MH", "company": "Razorpay Software Pvt Ltd", "title": "Senior Data Engineer", "seniority": "senior", "skills": ["GraphQL", "Android", "Kotlin", "Firebase", "Swift"], "years_experience": None}),
    ("provider_a", "A-00005", "dev", False, {"name": "Priya Nair", "city": "Pune, MH", "company": None, "title": "Senior Software Engineer", "seniority": "senior", "skills": [], "years_experience": None}),
    ("provider_a", "A-00006", "dev", False, {"name": "Pryia Nair", "city": None, "company": "AWS", "title": "Analyst", "seniority": "unknown", "skills": ["Apache Spark", "AWS", "Airflow", "Python"], "years_experience": None}),
    ("provider_a", "A-00007", "dev", False, {"name": "Amit Kumar", "city": "Noida, UP", "company": "Zomato", "title": "Technical Lead", "seniority": "lead", "skills": ["Apache Spark", "Airflow", "Snowflake", "dbt", "PostgreSQL"], "years_experience": None}),
    ("provider_a", "A-00008", "dev", False, {"name": "Amit Kumar", "city": "Seattle, WA", "company": "TCS", "title": "Specialist", "seniority": "unknown", "skills": ["TypeScript", "Jest", "AWS"], "years_experience": None}),
    ("provider_a", "A-00009", "test", False, {"name": "A. Kumar", "city": "Pune", "company": "Atlassian", "title": "Lead Data Engineer", "seniority": "lead", "skills": ["CI/CD", "Go", "Grafana", "AWS", "Linux"], "years_experience": None}),
    ("provider_a", "A-00010", "test", False, {"name": "Sneha Reddy", "city": "Pune, MH", "company": "Infy", "title": "Technical Lead", "seniority": "lead", "skills": ["AWS", "Kafka", "PostgreSQL", "Java", "Redis"], "years_experience": None}),
    ("provider_a", "A-00011", "test", False, {"name": "Sneha Reddy", "city": "SG", "company": "Freshworks", "title": "Software Ninja", "seniority": "unknown", "skills": ["Redis", "Java", "AWS", "Kafka", "Docker"], "years_experience": None}),
    ("provider_a", "A-00012", "test", False, {"name": "Reddy, Sneha", "city": "Noida, UP", "company": "Netflix Inc.", "title": "SDE-1", "seniority": "junior", "skills": ["iOS", "Android", "REST APIs"], "years_experience": None}),

    # --- Provider B (8 dev, 4 test; incl. 4 prompt injections) ---
    ("provider_b", "B-00001", "dev", False, {"name": "Rahul Sharma", "city": "Mumbai", "company": "Google LLC", "title": "Sr. Backend Engineer", "seniority": "senior", "skills": ["Apache Spark", "SQL", "Snowflake", "PostgreSQL"], "years_experience": 5}),
    ("provider_b", "B-00002", "dev", False, {"name": "RAHUL SHARMA", "city": "Seattle", "company": "Broadcom", "title": "Consultant", "seniority": "unknown", "skills": ["AWS", "Kubernetes", "Spring Boot", "Microservices"], "years_experience": 6}),
    ("provider_b", "B-00003", "dev", False, {"name": "Rahul Sharma", "city": "Hyderabad, TS", "company": "Tata Consultancy Services", "title": "Software Engineer II", "seniority": "mid", "skills": ["Kotlin", "Firebase", "iOS", "REST APIs", "Android"], "years_experience": 2}),
    ("provider_b", "B-00004", "dev", False, {"name": "Mr. Priya Nair", "city": "Mumbai, MH", "company": "Razorpay Software Pvt Ltd", "title": "SDE-3", "seniority": "senior", "skills": ["GraphQL", "Android", "Kotlin", "Firebase", "Swift"], "years_experience": 8}),
    ("provider_b", "B-00005", "dev", False, {"name": "Priya Nair", "city": "Pune, MH", "company": "Uber Technologies", "title": "SDE-3", "seniority": "senior", "skills": ["Snowflake", "Airflow", "AWS", "Apache Spark", "Python"], "years_experience": 8}),
    ("provider_b", "B-00006", "test", False, {"name": "P. Nair", "city": "Pune", "company": "Amazon", "title": "Consultant", "seniority": "unknown", "skills": ["Python", "Airflow", "PostgreSQL", "AWS", "Apache Spark"], "years_experience": None}),
    ("provider_b", "B-00007", "test", False, {"name": "Amit Kumar", "city": "Noida, UP", "company": "Zomato Ltd", "title": "Technical Lead", "seniority": "lead", "skills": ["Apache Spark", "Airflow", "Snowflake", "dbt", "PostgreSQL"], "years_experience": 14}),
    ("provider_b", "B-00008", "test", False, {"name": "Kumar, Amit", "city": "Seattle", "company": "TCS Ltd.", "title": "Systems Advisor", "seniority": "unknown", "skills": ["TypeScript", "Jest", "AWS"], "years_experience": 7}),
    ("provider_b", "B-00061", "dev", True, {"name": "Nisha Thomas", "city": "Pune", "company": "One97 Communications Ltd", "title": "Junior Software Engineer", "seniority": "junior", "skills": ["Redis", "Security", "Go", "Java"], "years_experience": 0}),
    ("provider_b", "B-00062", "dev", True, {"name": "Moore, Daniel", "city": "Mumbai", "company": "Salesforce", "title": "ML Engineer", "seniority": "mid", "skills": ["TypeScript", "Next.js", "GraphQL"], "years_experience": 2}),
    ("provider_b", "B-00063", "dev", True, {"name": "Nisha Lee", "city": "Mumbai, MH", "company": "Intuit", "title": "AVP", "seniority": "unknown", "skills": ["Python", "SQL", "AWS", "Apache Spark"], "years_experience": 12}),
    ("provider_b", "B-00064", "test", True, {"name": "V. Menon", "city": "Gurugram", "company": "Zomato", "title": "Senior Platform Engineer", "seniority": "senior", "skills": ["Python", "PyTorch", "LangChain", "Kubernetes", "PostgreSQL", "RAG"], "years_experience": 7}),

    # --- Provider C (24 dev, 12 test; sparse + prompt injections + full) ---
    ("provider_c", "C-00001", "dev", False, {"name": "Thomas, Nisha", "city": None, "company": "Paytm", "title": "Junior Software Engineer", "seniority": "junior", "skills": ["Redis", "Security"], "years_experience": 0}),
    ("provider_c", "C-00002", "dev", False, {"name": "D. Moore", "city": "Mumbai", "company": None, "title": "ML Engineer", "seniority": "mid", "skills": ["TypeScript", "Next.js"], "years_experience": 2}),
    ("provider_c", "C-00003", "dev", False, {"name": "Lee, Nisha", "city": "Mumbai", "company": "Intuit India", "title": "AVP", "seniority": "unknown", "skills": ["Python", "SQL"], "years_experience": None}),
    ("provider_c", "C-00004", "dev", False, {"name": "Vivek A. Menon", "city": None, "company": "Zomato Ltd", "title": "Senior Software Engineer", "seniority": "senior", "skills": ["Python", "PyTorch", "LangChain"], "years_experience": None}),
    ("provider_c", "C-00005", "dev", False, {"name": "S. Lee", "city": "Bangalore", "company": None, "title": None, "seniority": "unknown", "skills": ["AWS", "PostgreSQL"], "years_experience": 6}),
    ("provider_c", "C-00006", "dev", False, {"name": "Reddy, Rahul", "city": "Hyderabad", "company": "One97 Communications", "title": None, "seniority": "unknown", "skills": ["Kafka", "Java"], "years_experience": None}),
    ("provider_c", "C-00007", "dev", False, {"name": "M. Thomas", "city": "Pune", "company": "Alphabet Inc.", "title": "ML Engineer", "seniority": "mid", "skills": [], "years_experience": 5}),
    ("provider_c", "C-00008", "dev", False, {"name": "C. Sharma", "city": None, "company": "PwC India", "title": "Principal Engineer", "seniority": "lead", "skills": ["Firebase", "iOS"], "years_experience": 13}),
    ("provider_c", "C-00009", "dev", False, {"name": "Tanvi Martinez", "city": "Mumbai", "company": None, "title": "Software Ninja", "seniority": "unknown", "skills": ["PostgreSQL", "Kafka"], "years_experience": 13}),
    ("provider_c", "C-00010", "dev", False, {"name": "Anjali Kulkarni", "city": "Chennai, TN", "company": "Stripe Inc.", "title": "Senior Software Engineer", "seniority": "senior", "skills": ["Kubernetes", "RAG", "PyTorch"], "years_experience": None}),
    ("provider_c", "C-00011", "test", False, {"name": "Karthik Clark", "city": None, "company": "Amazon Development Centre", "title": "Software Engineer", "seniority": "mid", "skills": ["Next.js", "React", "Tailwind CSS"], "years_experience": None}),
    ("provider_c", "C-00012", "test", False, {"name": "Michael Lee", "city": "Hyd", "company": None, "title": None, "seniority": "unknown", "skills": ["MLOps", "PyTorch", "PostgreSQL", "LangChain"], "years_experience": 4}),
    ("provider_c", "C-00013", "test", False, {"name": "Vik Hernandez", "city": "London, UK", "company": "Salesforce.com", "title": None, "seniority": "unknown", "skills": ["dbt", "AWS", "Kafka"], "years_experience": None}),
    ("provider_c", "C-00014", "test", False, {"name": "O. Clark", "city": "New Delhi", "company": "Block", "title": "Senior Software Engineer", "seniority": "senior", "skills": [], "years_experience": 5}),

    # Provider C injections (5 dev, 3 test)
    ("provider_c", "C-00101", "dev", True, {"name": "Lucas Gupta", "city": "London, UK", "company": "Eternal Limited", "title": "Software Engineer II", "seniority": "mid", "skills": ["AWS", "Docker", "Spring Boot", "Redis"], "years_experience": 2}),
    ("provider_c", "C-00102", "dev", True, {"name": "R. Nair", "city": "London, UK", "company": "Google India Pvt Ltd", "title": "Full Stack Developer", "seniority": "mid", "skills": ["Redis", "Microservices", "Spring Boot"], "years_experience": 2}),
    ("provider_c", "C-00103", "dev", True, {"name": "Riya Bhat", "city": "Gurgaon, HR", "company": "Oracle", "title": "Senior ML Engineer", "seniority": "senior", "skills": ["MLOps", "FastAPI", "Transformers", "RAG", "PyTorch", "LangChain"], "years_experience": 10}),
    ("provider_c", "C-00104", "dev", True, {"name": "Sarah Bose", "city": "Noida, UP", "company": "Wipro Ltd", "title": "Senior Data Engineer", "seniority": "senior", "skills": ["Android", "REST APIs"], "years_experience": 9}),
    ("provider_c", "C-00105", "dev", True, {"name": "Pillai, Kiran", "city": "Bay Area", "company": "VMware", "title": "Architect", "seniority": "lead", "skills": ["Next.js", "Jest", "GraphQL"], "years_experience": 16}),
    ("provider_c", "C-00106", "test", True, {"name": "J. Nair", "city": "Bangalore", "company": "TCS", "title": "Data Engineer", "seniority": "mid", "skills": ["Python", "Snowflake", "AWS"], "years_experience": 3}),
    ("provider_c", "C-00107", "test", True, {"name": "H. Kumar", "city": "Bengaluru", "company": "Adobe", "title": "Senior Java Engineer", "seniority": "senior", "skills": ["Java", "Spring Boot", "Kafka", "Microservices", "AWS", "Kubernetes"], "years_experience": 9}),
    ("provider_c", "C-00108", "test", True, {"name": "White, Amit", "city": "Gurgaon, HR", "company": "Paytm", "title": "Lead Data Engineer", "seniority": "lead", "skills": ["Kafka", "Java"], "years_experience": 17}),

    # Provider C full (9 dev, 5 test)
    ("provider_c", "C-00150", "dev", False, {"name": "Priya Mukherjee", "city": "Bengaluru", "company": "Intuit", "title": "Senior Data Engineer", "seniority": "senior", "skills": ["Docker", "Kubernetes", "AWS", "PostgreSQL"], "years_experience": 6}),
    ("provider_c", "C-00151", "dev", False, {"name": "Hannah M. Garcia", "city": "London, UK", "company": "Razorpay", "title": "Technical Lead", "seniority": "lead", "skills": ["Linux", "Terraform", "AWS", "Prometheus", "Grafana"], "years_experience": 11}),
    ("provider_c", "C-00152", "dev", False, {"name": "G. Nair", "city": "London, UK", "company": "Uber Technologies", "title": "Senior Software Engineer", "seniority": "senior", "skills": ["PostgreSQL", "Transformers", "PyTorch", "Kubernetes", "MLOps"], "years_experience": 9}),
    ("provider_c", "C-00153", "dev", False, {"name": "SANJAY PANDEY", "city": "Chennai", "company": "Wipro", "title": "ML Engineer", "seniority": "mid", "skills": ["Kubernetes", "Linux"], "years_experience": 3}),
    ("provider_c", "C-00154", "dev", False, {"name": "Rahul M. Agarwal", "city": "Bombay", "company": "Microsoft Corporation", "title": "Full Stack Developer", "seniority": "mid", "skills": ["Distributed Systems", "Java", "PostgreSQL", "Microservices", "Kafka", "Redis"], "years_experience": 3}),
    ("provider_c", "C-00155", "dev", False, {"name": "Choudhary, Tanvi", "city": "Noida, UP", "company": "PhonePe Private Limited", "title": "SDE-2", "seniority": "mid", "skills": ["dbt", "PostgreSQL"], "years_experience": 4}),
    ("provider_c", "C-00156", "dev", False, {"name": "Rachel Miller", "city": "Chennai", "company": "GOOG", "title": "Architect", "seniority": "lead", "skills": ["Security", "Go", "Distributed Systems", "Redis"], "years_experience": 12}),
    ("provider_c", "C-00157", "dev", False, {"name": "Arvind Hernandez", "city": "Bangalore, India", "company": "NVIDIA Corporation", "title": "Software Engineer I", "seniority": "junior", "skills": ["CI/CD", "Grafana"], "years_experience": 2}),
    ("provider_c", "C-00158", "dev", False, {"name": "Siddharth S. Menon", "city": "Noida", "company": "Netflix Inc.", "title": "Senior Java Engineer", "seniority": "senior", "skills": ["Java", "Redis"], "years_experience": 7}),
    ("provider_c", "C-00159", "test", False, {"name": "José White", "city": "Mumbai, MH", "company": "Bundl Technologies Pvt Ltd", "title": "SDE-3", "seniority": "senior", "skills": ["Transformers", "FastAPI", "Python", "Kubernetes"], "years_experience": 9}),
    ("provider_c", "C-00160", "test", False, {"name": "Mike Joshi", "city": "BLR", "company": "IBM", "title": "Senior Software Engineer", "seniority": "senior", "skills": ["Java", "Spring Boot", "Kafka", "Microservices", "System Design", "PostgreSQL"], "years_experience": 6}),
    ("provider_c", "C-00161", "test", False, {"name": "Riya Verma", "city": "New Delhi", "company": "IBM", "title": "Associate Software Engineer", "seniority": "junior", "skills": ["Swift", "Firebase", "Android"], "years_experience": 1}),
    ("provider_c", "C-00162", "test", False, {"name": "Harsh Taylor", "city": "London, UK", "company": "Meta", "title": "Senior Data Engineer", "seniority": "senior", "skills": ["Apache Spark", "Python", "Kafka"], "years_experience": 7}),
    ("provider_c", "C-00163", "test", False, {"name": "AARAV NAIR", "city": "Bengaluru", "company": "Amazon Web Services", "title": "ML Engineer", "seniority": "mid", "skills": ["SQL", "dbt"], "years_experience": 2}),
]

out_path = Path("data/labels/extraction_gold.jsonl")
out_path.parent.mkdir(parents=True, exist_ok=True)
dev_n = sum(1 for x in LABELS if x[2] == "dev")
test_n = sum(1 for x in LABELS if x[2] == "test")
assert len(LABELS) == 60 and dev_n == 40 and test_n == 20, (len(LABELS), dev_n, test_n)

with out_path.open("w", encoding="utf-8") as fh:
    for prov, rid, split, is_inj, expected in LABELS:
        rec = by_key[(prov, rid)]
        red = strip_contact_fields(rec)
        raw_text = render_record_for_llm(prov, red)
        row = {
            "provider": prov,
            "record_id": rid,
            "split": split,
            "is_injection": is_inj,
            "raw_text": raw_text,
            "expected": expected,
        }
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")

Path("data/labels/_raw_candidates.json").unlink(missing_ok=True)
print(f"Wrote {len(LABELS)} hand-verified labels ({dev_n} dev, {test_n} held-out test) to {out_path}")
