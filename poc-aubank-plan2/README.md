This code demonstrates how to use Azure services to review a security checklist.
During the review it also queries a previously imported RAG vector database for applicable guidelines.

## Provisioned Azure Services

| Resource | Name | Description |
|--|--|--|
| Resource group | tlanp-genesis-poc | Container for all Azure services used in this sample. |
| Storage account | tlanpgenesisdev1105 | Stores guideline files; currently unused because the search service lacks read permission. |
| Search service | tlanp-genesis-poc-search | Index: `docs`, schema shown below. |
| Azure OpenAI | tlanp-genesis-openai | Models: `text-embedding-ada-002`, `review-llm(gpt-4o-mini)`. |


### Index Schema
```
id	Edm.String	key
content	Edm.String
vector	Collection(Edm.Single)	Vector（Dim=1536）
```


## Implementation

1. `1-import-guideline-vectordb.py`: Imports guidelines into the vector database using the `text-embedding-ada-002` model.
2. `2-review-checklist.py`: Reviews the checklist using the RAG workflow.

## Test Data
`./dummy-data/0-system_requirements.txt`: The document need to be review.
`./dummy-data/1-security_check_list.txt`: Checklist to be reviewed by the assistant.  
`./dummy-data/2-company_security_guidline.txt`: Guideline corpus for RAG retrieval.  
`./review_result`: Output directory for review results.

`./data_from_au/guideline.txt`: 
FILE: 情報セキュリティ管理手続（銀行グループ会社用）＜システム管理スタンダード＞(20230401).docx
https://drive.google.com/drive/folders/1ZMFhWyxPrZqTj6E3ozh6Uoa4bNrBNtq8

