from django.core.management.base import BaseCommand
from verification.services import AWSRekognitionService
import boto3
from django.conf import settings

class Command(BaseCommand):
    help = 'Setup AWS resources for face verification'

    def handle(self, *args, **options):
        self.stdout.write('Setting up AWS resources...')

        aws_service = AWSRekognitionService()

        self.stdout.write('Creating Rekognition collection...')
        if aws_service.create_collection():
            self.stdout.write(self.style.SUCCESS('✓ Rekognition collection created/verified'))
        else:
            self.stdout.write(self.style.ERROR('✗ Failed to create Rekognition collection'))

        self.stdout.write('Checking S3 bucket...')
        try:
            s3_client = boto3.client(
                's3',
                aws_access_key_id=settings.AWS_ACCESS_KEY_ID,
                aws_secret_access_key=settings.AWS_SECRET_ACCESS_KEY,
                region_name=settings.AWS_REGION
            )

            s3_client.head_bucket(Bucket=settings.AWS_STORAGE_BUCKET_NAME)
            self.stdout.write(self.style.SUCCESS(f'✓ S3 bucket "{settings.AWS_STORAGE_BUCKET_NAME}" exists'))
        except Exception as e:
            self.stdout.write(self.style.WARNING(f'⚠ S3 bucket check failed: {e}'))
            self.stdout.write('Creating S3 bucket...')
            try:
                if settings.AWS_REGION == 'us-east-1':
                    s3_client.create_bucket(Bucket=settings.AWS_STORAGE_BUCKET_NAME)
                else:
                    s3_client.create_bucket(
                        Bucket=settings.AWS_STORAGE_BUCKET_NAME,
                        CreateBucketConfiguration={'LocationConstraint': settings.AWS_REGION}
                    )
                self.stdout.write(self.style.SUCCESS(f'✓ S3 bucket "{settings.AWS_STORAGE_BUCKET_NAME}" created'))
            except Exception as create_error:
                self.stdout.write(self.style.ERROR(f'✗ Failed to create S3 bucket: {create_error}'))

        self.stdout.write(self.style.SUCCESS('\nAWS setup complete!'))
