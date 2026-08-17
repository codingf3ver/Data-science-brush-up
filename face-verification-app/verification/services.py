import boto3
from django.conf import settings
from botocore.exceptions import ClientError
import logging
import uuid
from io import BytesIO
from PIL import Image

logger = logging.getLogger(__name__)

class AWSRekognitionService:
    def __init__(self):
        self.rekognition_client = boto3.client(
            'rekognition',
            aws_access_key_id=settings.AWS_ACCESS_KEY_ID,
            aws_secret_access_key=settings.AWS_SECRET_ACCESS_KEY,
            region_name=settings.AWS_REGION
        )
        self.s3_client = boto3.client(
            's3',
            aws_access_key_id=settings.AWS_ACCESS_KEY_ID,
            aws_secret_access_key=settings.AWS_SECRET_ACCESS_KEY,
            region_name=settings.AWS_REGION
        )
        self.collection_id = settings.REKOGNITION_COLLECTION_ID
        self.bucket_name = settings.AWS_STORAGE_BUCKET_NAME

    def create_collection(self):
        try:
            response = self.rekognition_client.create_collection(
                CollectionId=self.collection_id
            )
            logger.info(f"Collection created: {response}")
            return True
        except ClientError as e:
            if e.response['Error']['Code'] == 'ResourceAlreadyExistsException':
                logger.info(f"Collection {self.collection_id} already exists")
                return True
            else:
                logger.error(f"Error creating collection: {e}")
                return False

    def upload_to_s3(self, image_file, user_id):
        try:
            file_extension = image_file.name.split('.')[-1]
            s3_key = f"face_images/{user_id}/{uuid.uuid4()}.{file_extension}"

            self.s3_client.upload_fileobj(
                image_file,
                self.bucket_name,
                s3_key,
                ExtraArgs={'ContentType': image_file.content_type}
            )

            logger.info(f"Image uploaded to S3: {s3_key}")
            return s3_key
        except Exception as e:
            logger.error(f"Error uploading to S3: {e}")
            return None

    def detect_faces(self, image_bytes):
        try:
            response = self.rekognition_client.detect_faces(
                Image={'Bytes': image_bytes},
                Attributes=['ALL']
            )

            if not response['FaceDetails']:
                return {'success': False, 'message': 'No face detected in image'}

            if len(response['FaceDetails']) > 1:
                return {'success': False, 'message': 'Multiple faces detected. Please upload image with single face'}

            face = response['FaceDetails'][0]

            quality_checks = {
                'brightness': face.get('Quality', {}).get('Brightness', 0),
                'sharpness': face.get('Quality', {}).get('Sharpness', 0),
                'confidence': face.get('Confidence', 0)
            }

            if quality_checks['brightness'] < 40 or quality_checks['brightness'] > 80:
                return {'success': False, 'message': 'Image brightness is not optimal'}

            if quality_checks['sharpness'] < 50:
                return {'success': False, 'message': 'Image is not sharp enough'}

            if quality_checks['confidence'] < 90:
                return {'success': False, 'message': 'Face detection confidence is too low'}

            return {'success': True, 'face_details': face, 'quality': quality_checks}

        except Exception as e:
            logger.error(f"Error detecting faces: {e}")
            return {'success': False, 'message': str(e)}

    def index_face(self, s3_key, external_image_id):
        try:
            response = self.rekognition_client.index_faces(
                CollectionId=self.collection_id,
                Image={
                    'S3Object': {
                        'Bucket': self.bucket_name,
                        'Name': s3_key
                    }
                },
                ExternalImageId=external_image_id,
                MaxFaces=1,
                QualityFilter='AUTO',
                DetectionAttributes=['ALL']
            )

            if response['FaceRecords']:
                face_id = response['FaceRecords'][0]['Face']['FaceId']
                logger.info(f"Face indexed successfully: {face_id}")
                return {'success': True, 'face_id': face_id}
            else:
                return {'success': False, 'message': 'No face could be indexed'}

        except Exception as e:
            logger.error(f"Error indexing face: {e}")
            return {'success': False, 'message': str(e)}

    def search_face_by_image(self, image_bytes, threshold=80):
        try:
            response = self.rekognition_client.search_faces_by_image(
                CollectionId=self.collection_id,
                Image={'Bytes': image_bytes},
                MaxFaces=1,
                FaceMatchThreshold=threshold
            )

            if response['FaceMatches']:
                match = response['FaceMatches'][0]
                return {
                    'success': True,
                    'matched': True,
                    'face_id': match['Face']['FaceId'],
                    'external_image_id': match['Face']['ExternalImageId'],
                    'similarity': match['Similarity'],
                    'confidence': match['Face']['Confidence']
                }
            else:
                return {
                    'success': True,
                    'matched': False,
                    'message': 'No matching face found'
                }

        except ClientError as e:
            if e.response['Error']['Code'] == 'InvalidParameterException':
                return {'success': False, 'message': 'No face detected in the image'}
            logger.error(f"Error searching face: {e}")
            return {'success': False, 'message': str(e)}

    def delete_face(self, face_id):
        try:
            response = self.rekognition_client.delete_faces(
                CollectionId=self.collection_id,
                FaceIds=[face_id]
            )
            logger.info(f"Face deleted: {face_id}")
            return True
        except Exception as e:
            logger.error(f"Error deleting face: {e}")
            return False

    def delete_from_s3(self, s3_key):
        try:
            self.s3_client.delete_object(
                Bucket=self.bucket_name,
                Key=s3_key
            )
            logger.info(f"S3 object deleted: {s3_key}")
            return True
        except Exception as e:
            logger.error(f"Error deleting from S3: {e}")
            return False

def validate_image(image_file):
    try:
        img = Image.open(image_file)

        if img.format not in ['JPEG', 'PNG']:
            return {'valid': False, 'message': 'Only JPEG and PNG formats are supported'}

        if img.size[0] < 80 or img.size[1] < 80:
            return {'valid': False, 'message': 'Image dimensions must be at least 80x80 pixels'}

        max_size = 5 * 1024 * 1024
        image_file.seek(0, 2)
        size = image_file.tell()
        image_file.seek(0)

        if size > max_size:
            return {'valid': False, 'message': 'Image size must be less than 5MB'}

        return {'valid': True}

    except Exception as e:
        return {'valid': False, 'message': f'Invalid image file: {str(e)}'}
