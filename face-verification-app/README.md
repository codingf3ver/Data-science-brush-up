# Face Verification Application

A Django-based face verification system using AWS Rekognition for secure user authentication through facial recognition.

## 🚀 Features

- **User Registration & Authentication**: Standard username/password authentication
- **Face Enrollment**: Upload 1-5 photos to register your face
- **Face Verification**: Verify identity using a live selfie
- **AWS Rekognition Integration**: AI-powered face detection and matching
- **AWS S3 Storage**: Secure image storage in the cloud
- **Quality Validation**: Automatic checks for face quality, brightness, and sharpness
- **Verification Logs**: Track all verification attempts with confidence scores
- **Admin Dashboard**: Manage users, images, and verification logs
- **REST API**: Full API for integration with mobile/web apps

## 🏗️ Architecture

### Tech Stack
- **Backend**: Django 6.0, Django REST Framework
- **Database**: SQLite (dev), PostgreSQL-ready for production
- **Cloud Services**: 
  - AWS Rekognition (face detection & matching)
  - AWS S3 (image storage)
- **Frontend**: Simple HTML/CSS/JavaScript demo interface

### Key Components

1. **Models**:
   - `UserProfile`: Extends Django User with face registration data
   - `FaceImage`: Stores uploaded face images with S3 references
   - `VerificationLog`: Tracks verification attempts and results

2. **Services**:
   - `AWSRekognitionService`: Handles all AWS Rekognition operations
   - Image validation and quality checks
   - S3 upload/delete operations

3. **API Endpoints**:
   - `/api/register/` - User registration
   - `/api/login/` - User login
   - `/api/profile/enroll_face/` - Enroll face images
   - `/api/profile/verify_face/` - Verify face via selfie
   - `/api/profile/verification_history/` - Get verification logs

## 📋 Prerequisites

- Python 3.12+
- AWS Account with:
  - IAM user with Rekognition and S3 permissions
  - Access Key ID and Secret Access Key
- pip and virtualenv

## 🛠️ Installation

### 1. Clone and Setup Environment

```bash
cd face-verification-app
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. AWS Configuration

#### Create IAM User with Required Permissions

Create an IAM policy with the following permissions:

```json
{
    "Version": "2012-10-17",
    "Statement": [
        {
            "Effect": "Allow",
            "Action": [
                "rekognition:CreateCollection",
                "rekognition:DeleteCollection",
                "rekognition:IndexFaces",
                "rekognition:SearchFacesByImage",
                "rekognition:DeleteFaces",
                "rekognition:DetectFaces"
            ],
            "Resource": "*"
        },
        {
            "Effect": "Allow",
            "Action": [
                "s3:PutObject",
                "s3:GetObject",
                "s3:DeleteObject",
                "s3:CreateBucket",
                "s3:ListBucket"
            ],
            "Resource": [
                "arn:aws:s3:::your-bucket-name",
                "arn:aws:s3:::your-bucket-name/*"
            ]
        }
    ]
}
```

### 3. Environment Variables

Copy the example environment file and configure:

```bash
cp .env.example .env
```

Edit `.env` with your AWS credentials:

```env
# AWS Credentials
AWS_ACCESS_KEY_ID=your_access_key_here
AWS_SECRET_ACCESS_KEY=your_secret_key_here
AWS_REGION=us-east-1

# AWS S3 Configuration
AWS_STORAGE_BUCKET_NAME=face-verification-bucket

# AWS Rekognition Collection
REKOGNITION_COLLECTION_ID=face-verification-collection

# Django Settings
SECRET_KEY=your-secret-key-here
DEBUG=True
ALLOWED_HOSTS=localhost,127.0.0.1
```

### 4. Database Setup

```bash
python manage.py makemigrations
python manage.py migrate
```

### 5. Create Admin User

```bash
python manage.py createsuperuser
```

### 6. Setup AWS Resources

This command creates the Rekognition collection and S3 bucket:

```bash
python manage.py setup_aws
```

### 7. Run Development Server

```bash
python manage.py runserver
```

Visit:
- **Application**: http://localhost:8000
- **Admin Panel**: http://localhost:8000/admin
- **API Root**: http://localhost:8000/api/

## 📱 Usage

### Web Interface

1. **Register**: Create a new account with username, email, and password
2. **Login**: Authenticate with your credentials
3. **Enroll Face**: Upload 1-5 clear photos of your face
4. **Verify**: Take a selfie to verify your identity

### API Usage

#### 1. Register User

```bash
curl -X POST http://localhost:8000/api/register/ \
  -H "Content-Type: application/json" \
  -d '{
    "username": "john_doe",
    "email": "john@example.com",
    "password": "secure_password",
    "password_confirm": "secure_password",
    "first_name": "John",
    "last_name": "Doe"
  }'
```

#### 2. Login

```bash
curl -X POST http://localhost:8000/api/login/ \
  -H "Content-Type: application/json" \
  -d '{
    "username": "john_doe",
    "password": "secure_password"
  }' \
  -c cookies.txt
```

#### 3. Enroll Face

```bash
curl -X POST http://localhost:8000/api/profile/enroll_face/ \
  -b cookies.txt \
  -F "images=@photo1.jpg" \
  -F "images=@photo2.jpg" \
  -F "images=@photo3.jpg"
```

#### 4. Verify Face

```bash
curl -X POST http://localhost:8000/api/profile/verify_face/ \
  -b cookies.txt \
  -F "selfie=@selfie.jpg"
```

Response:
```json
{
    "success": true,
    "verified": true,
    "message": "Face verified successfully",
    "similarity": 98.5,
    "confidence": 99.9
}
```

#### 5. Get Verification History

```bash
curl -X GET http://localhost:8000/api/profile/verification_history/ \
  -b cookies.txt
```

## 🔒 Security Best Practices

### For Production:

1. **Environment Variables**:
   - Never commit `.env` file
   - Use AWS Secrets Manager or similar for credentials

2. **Django Settings**:
   - Set `DEBUG=False`
   - Configure proper `ALLOWED_HOSTS`
   - Use strong `SECRET_KEY`

3. **AWS**:
   - Use IAM roles instead of access keys when possible
   - Enable S3 bucket encryption
   - Set proper bucket policies and CORS

4. **Database**:
   - Use PostgreSQL for production
   - Enable SSL connections
   - Regular backups

5. **HTTPS**:
   - Use SSL/TLS certificates
   - Enable HTTPS only in production

## 📊 Database Schema

### UserProfile
- `user` (OneToOne with Django User)
- `face_id` (AWS Rekognition Face ID)
- `is_face_registered` (Boolean)
- `created_at`, `updated_at`

### FaceImage
- `user_profile` (ForeignKey)
- `image` (ImageField)
- `s3_key` (S3 object key)
- `uploaded_at`
- `is_primary` (Boolean)

### VerificationLog
- `user_profile` (ForeignKey)
- `status` (success/failed/error)
- `confidence` (Float)
- `similarity` (Float)
- `timestamp`
- `error_message`

## 🧪 Testing

### Image Requirements

For best results:
- **Format**: JPEG or PNG
- **Minimum size**: 80x80 pixels
- **Maximum size**: 5MB
- **Face requirements**: 
  - Single face per image
  - Face should be clearly visible
  - Good lighting (brightness 40-80%)
  - Sharp image (sharpness > 50%)
  - Face detection confidence > 90%

### Test with Sample Images

```bash
# Test face detection
python manage.py shell
from verification.services import AWSRekognitionService
service = AWSRekognitionService()

with open('test_image.jpg', 'rb') as f:
    result = service.detect_faces(f.read())
    print(result)
```

## 🚀 Deployment

### AWS Elastic Beanstalk

1. Install EB CLI
2. Initialize: `eb init`
3. Create environment: `eb create`
4. Deploy: `eb deploy`

### Docker

```bash
# Build image
docker build -t face-verification-app .

# Run container
docker run -p 8000:8000 --env-file .env face-verification-app
```

### Heroku

```bash
heroku create your-app-name
heroku config:set AWS_ACCESS_KEY_ID=xxx
heroku config:set AWS_SECRET_ACCESS_KEY=xxx
git push heroku main
```

## 🔧 Troubleshooting

### AWS Rekognition Errors

**Collection already exists**:
```bash
# Delete existing collection
python manage.py shell
from verification.services import AWSRekognitionService
service = AWSRekognitionService()
service.rekognition_client.delete_collection(CollectionId='face-verification-collection')
```

**No face detected**:
- Check image quality
- Ensure face is clearly visible
- Try different lighting conditions

### S3 Upload Errors

**Bucket doesn't exist**:
```bash
python manage.py setup_aws
```

**Permission denied**:
- Verify IAM permissions
- Check AWS credentials in `.env`

## 📈 Performance Considerations

- **Rekognition Costs**: ~$1 per 1,000 images indexed, ~$1 per 1,000 searches
- **S3 Storage**: ~$0.023 per GB/month
- **Response Times**: 
  - Face detection: ~300-500ms
  - Face verification: ~500-800ms

## 🔄 Future Enhancements

- [ ] Liveness detection (blink, turn head)
- [ ] Multi-factor authentication
- [ ] Mobile app (React Native/Flutter)
- [ ] Real-time video verification
- [ ] Face mask detection
- [ ] Age verification
- [ ] Emotion detection
- [ ] PostgreSQL migration
- [ ] Redis caching
- [ ] Celery for async tasks
- [ ] WebSockets for real-time updates

## 📄 License

MIT License - feel free to use this project for learning or commercial purposes.

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first to discuss what you would like to change.

## 📞 Support

For issues and questions:
- Create a GitHub issue
- Check AWS Rekognition documentation
- Review Django REST Framework docs

## 🙏 Acknowledgments

- AWS Rekognition for face detection/matching
- Django & DRF community
- Boto3 for AWS SDK
