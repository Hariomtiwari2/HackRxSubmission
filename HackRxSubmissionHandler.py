import json
import boto3
import requests
import time
import os
import email
from email import policy
from botocore.config import Config # New import for retry configuration

# --- Environment Variables ---
KB_ID = os.environ.get("KNOWLEDGE_BASE_ID")
DATA_SOURCE_ID = os.environ.get("DATA_SOURCE_ID")
S3_BUCKET_NAME = os.environ.get("S3_BUCKET_NAME")
MODEL_ID = "meta.llama3-70b-instruct-v1:0"
REGION = "ap-south-1"
MODEL_ARN = f'arn:aws:bedrock:{REGION}::foundation-model/{MODEL_ID}'
BEARER_TOKEN = "8809fa07f800b1fc429d71c6ed366dfadb95ef470bf81546d3873186422303f9"

# --- START: UPDATED AWS CLIENT CONFIGURATION ---
# Configure a retry strategy with exponential backoff
retry_config = Config(
    retries={
        'max_attempts': 10,
        'mode': 'adaptive'
    }
)

# --- AWS Clients ---
s3_client = boto3.client('s3')
bedrock_agent_client = boto3.client('bedrock-agent', region_name=REGION, config=retry_config)
bedrock_agent_runtime_client = boto3.client('bedrock-agent-runtime', region_name=REGION, config=retry_config)
# --- END: UPDATED AWS CLIENT CONFIGURATION ---


def lambda_handler(event, context):
    """
    Handles the entire hackathon submission workflow in a single call.
    """
    # 1. Authorize Request
    auth_header = event.get('headers', {}).get('authorization', '')
    if f"Bearer {BEARER_TOKEN}" != auth_header:
        return {'statusCode': 401, 'body': json.dumps('Unauthorized')}

    # 2. Parse Request Body
    try:
        body = json.loads(event.get('body', '{}'))
        doc_url = body.get('documents')
        questions = body.get('questions', [])
        if not doc_url or not questions:
            raise ValueError("Missing 'documents' URL or 'questions' list.")
    except Exception as e:
        return {'statusCode': 400, 'body': json.dumps(f"Invalid request body: {e}")}

    try:
        # 3. Download and process document
        print("Step 3: Downloading and processing document...")
        response = requests.get(doc_url)
        response.raise_for_status()
        
        file_content = response.content
        file_name_from_url = doc_url.split('/')[-1].split('?')[0] 
        
        s3_key = file_name_from_url
        s3_body = file_content

        if file_name_from_url.lower().endswith('.eml'):
            print("Email document detected. Extracting text body...")
            msg = email.message_from_bytes(file_content, policy=policy.default)
            
            plain_text_body = ""
            if msg.is_multipart():
                for part in msg.walk():
                    if part.get_content_type() == 'text/plain':
                        payload = part.get_payload(decode=True)
                        charset = part.get_content_charset() or 'utf-8'
                        plain_text_body = payload.decode(charset, 'ignore')
                        break 
            else:
                if msg.get_content_type() == 'text/plain':
                    payload = msg.get_payload(decode=True)
                    charset = msg.get_content_charset() or 'utf-8'
                    plain_text_body = payload.decode(charset, 'ignore')

            if not plain_text_body:
                raise ValueError("Could not extract a plain text body from the email.")

            s3_key = os.path.splitext(file_name_from_url)[0] + ".txt"
            s3_body = plain_text_body.encode('utf-8')
        
        print(f"Uploading to S3 with key: {s3_key}")
        s3_client.put_object(Bucket=S3_BUCKET_NAME, Key=s3_key, Body=s3_body)

        # 4. Start Knowledge Base Sync (Ingestion)
        print("Step 4: Starting knowledge base sync...")
        ingestion_job = bedrock_agent_client.start_ingestion_job(
            knowledgeBaseId=KB_ID,
            dataSourceId=DATA_SOURCE_ID
        )
        ingestion_job_id = ingestion_job['ingestionJob']['ingestionJobId']

        # 5. Wait for Sync to Complete
        print(f"Step 5: Waiting for ingestion job {ingestion_job_id} to complete...")
        while True:
            job_status = bedrock_agent_client.get_ingestion_job(
                knowledgeBaseId=KB_ID,
                dataSourceId=DATA_SOURCE_ID,
                ingestionJobId=ingestion_job_id
            )['ingestionJob']['status']
            
            if job_status == 'COMPLETE':
                print("Ingestion complete.")
                break
            elif job_status in ['FAILED', 'STOPPED']:
                raise Exception(f"Ingestion job failed with status: {job_status}")
            
            print(f"Current status: {job_status}. Waiting...")
            time.sleep(10)

        # 6. Query for each question in the list
        print("Step 6: Answering questions...")
        answers = []
        for question in questions:
            print(f"Processing question: {question}")
            response = bedrock_agent_runtime_client.retrieve_and_generate(
                input={'text': question},
                retrieveAndGenerateConfiguration={
                    'type': 'KNOWLEDGE_BASE',
                    'knowledgeBaseConfiguration': {
                        'knowledgeBaseId': KB_ID,
                        'modelArn': MODEL_ARN,
                        'retrievalConfiguration': {
                            'vectorSearchConfiguration': {'numberOfResults': 3}
                        }
                    }
                }
            )
            answers.append(response['output']['text'])

        # 7. Return the final list of answers
        return {
            'statusCode': 200,
            'headers': {'Content-Type': 'application/json'},
            'body': json.dumps({'answers': answers})
        }

    except Exception as e:
        print(f"An error occurred: {e}")
        return {'statusCode': 500, 'body': json.dumps(f"An error occurred: {str(e)}")}
