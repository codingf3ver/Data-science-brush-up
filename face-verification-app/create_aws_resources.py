#!/usr/bin/env python3
"""
Script to create AWS resources for face verification app
"""

import boto3
from botocore.exceptions import ClientError
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

AWS_ACCESS_KEY_ID = os.getenv('AWS_ACCESS_KEY_ID')
AWS_SECRET_ACCESS_KEY = os.getenv('AWS_SECRET_ACCESS_KEY')
AWS_REGION = os.getenv('AWS_REGION', 'us-east-1')
BUCKET_NAME = os.getenv('AWS_STORAGE_BUCKET_NAME')
COLLECTION_ID = os.getenv('REKOGNITION_COLLECTION_ID', 'face-verification-collection')

print("=" * 70)
print("AWS Resources Setup for Face Verification App")
print("=" * 70)
print()

# Validate configuration
if not AWS_ACCESS_KEY_ID or not AWS_SECRET_ACCESS_KEY:
    print("❌ Error: AWS credentials not found in .env file")
    exit(1)

if not BUCKET_NAME:
    print("❌ Error: AWS_STORAGE_BUCKET_NAME not found in .env file")
    exit(1)

print(f"📍 AWS Region: {AWS_REGION}")
print(f"🪣 S3 Bucket: {BUCKET_NAME}")
print(f"🔍 Rekognition Collection: {COLLECTION_ID}")
print()

# Initialize AWS clients
try:
    s3_client = boto3.client(
        's3',
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
        region_name=AWS_REGION
    )

    rekognition_client = boto3.client(
        'rekognition',
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
        region_name=AWS_REGION
    )
    print("✅ AWS clients initialized successfully")
except Exception as e:
    print(f"❌ Error initializing AWS clients: {e}")
    exit(1)

print()
print("-" * 70)
print("Step 1: Creating S3 Bucket")
print("-" * 70)

# Create S3 bucket
try:
    # Check if bucket exists
    try:
        s3_client.head_bucket(Bucket=BUCKET_NAME)
        print(f"✅ S3 bucket '{BUCKET_NAME}' already exists")
    except ClientError as e:
        error_code = e.response['Error']['Code']
        if error_code == '404':
            # Bucket doesn't exist, create it
            print(f"📦 Creating S3 bucket '{BUCKET_NAME}'...")

            if AWS_REGION == 'us-east-1':
                # us-east-1 doesn't need LocationConstraint
                s3_client.create_bucket(Bucket=BUCKET_NAME)
            else:
                # Other regions need LocationConstraint
                s3_client.create_bucket(
                    Bucket=BUCKET_NAME,
                    CreateBucketConfiguration={'LocationConstraint': AWS_REGION}
                )

            print(f"✅ S3 bucket '{BUCKET_NAME}' created successfully!")

            # Enable versioning (optional but recommended)
            try:
                s3_client.put_bucket_versioning(
                    Bucket=BUCKET_NAME,
                    VersioningConfiguration={'Status': 'Enabled'}
                )
                print("✅ Bucket versioning enabled")
            except Exception as ve:
                print(f"⚠️  Warning: Could not enable versioning: {ve}")

            # Block public access (security best practice)
            try:
                s3_client.put_public_access_block(
                    Bucket=BUCKET_NAME,
                    PublicAccessBlockConfiguration={
                        'BlockPublicAcls': True,
                        'IgnorePublicAcls': True,
                        'BlockPublicPolicy': True,
                        'RestrictPublicBuckets': True
                    }
                )
                print("✅ Public access blocked (security)")
            except Exception as pe:
                print(f"⚠️  Warning: Could not block public access: {pe}")
        else:
            print(f"❌ Error checking bucket: {e}")
            raise

except Exception as e:
    print(f"❌ Error with S3 bucket: {e}")
    print("\nPossible issues:")
    print("  - Bucket name might be taken globally")
    print("  - Check AWS credentials and permissions")
    print("  - Verify IAM user has S3 permissions")
    exit(1)

print()
print("-" * 70)
print("Step 2: Creating Rekognition Collection")
print("-" * 70)

# Create Rekognition collection
try:
    # Check if collection exists
    try:
        rekognition_client.describe_collection(CollectionId=COLLECTION_ID)
        print(f"✅ Rekognition collection '{COLLECTION_ID}' already exists")
    except ClientError as e:
        error_code = e.response['Error']['Code']
        if error_code == 'ResourceNotFoundException':
            # Collection doesn't exist, create it
            print(f"🎭 Creating Rekognition collection '{COLLECTION_ID}'...")

            response = rekognition_client.create_collection(CollectionId=COLLECTION_ID)

            print(f"✅ Rekognition collection created successfully!")
            print(f"   Collection ARN: {response['CollectionArn']}")
            print(f"   Status Code: {response['StatusCode']}")
        else:
            print(f"❌ Error checking collection: {e}")
            raise

except Exception as e:
    print(f"❌ Error with Rekognition collection: {e}")
    print("\nPossible issues:")
    print("  - Check AWS credentials and permissions")
    print("  - Verify IAM user has Rekognition permissions")
    exit(1)

print()
print("=" * 70)
print("✅ AWS Setup Complete!")
print("=" * 70)
print()
print("Next steps:")
print("  1. Run: python manage.py migrate")
print("  2. Run: python manage.py createsuperuser")
print("  3. Run: python manage.py runserver")
print("  4. Open: http://localhost:8000")
print()
print("💡 Tip: Your AWS resources are now ready for face verification!")
print()
