# Setup Guide

## Quick Start (5 Minutes)

### Step 1: Install Dependencies

```bash
cd face-verification-app
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Step 2: AWS Account Setup

1. **Create AWS Account** (if you don't have one):
   - Visit: https://aws.amazon.com/
   - Click "Create an AWS Account"

2. **Create IAM User**:
   - Go to AWS Console → IAM → Users → Add User
   - Username: `face-verification-user`
   - Access type: ✓ Programmatic access
   - Attach policies:
     - `AmazonRekognitionFullAccess`
     - `AmazonS3FullAccess`
   - Save Access Key ID and Secret Access Key

### Step 3: Configure Environment

```bash
cp .env.example .env
nano .env  # or use any text editor
```

Update with your AWS credentials:
```env
AWS_ACCESS_KEY_ID=AKIAXXXXXXXXXXXXXXXX
AWS_SECRET_ACCESS_KEY=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
AWS_REGION=us-east-1
AWS_STORAGE_BUCKET_NAME=my-face-verification-bucket
```

### Step 4: Initialize Database

```bash
python manage.py makemigrations
python manage.py migrate
python manage.py createsuperuser
```

### Step 5: Setup AWS Resources

```bash
python manage.py setup_aws
```

This creates:
- Rekognition Collection
- S3 Bucket for images

### Step 6: Run Application

```bash
python manage.py runserver
```

Visit: http://localhost:8000

## Testing the Application

### 1. Web Interface Test

1. Open http://localhost:8000
2. Register a new user
3. Login with credentials
4. Upload 2-3 clear face photos
5. Take a selfie to verify

### 2. API Test

```bash
# Register
curl -X POST http://localhost:8000/api/register/ \
  -H "Content-Type: application/json" \
  -d '{
    "username": "testuser",
    "email": "test@example.com",
    "password": "Test123!@#",
    "password_confirm": "Test123!@#"
  }'

# Login
curl -X POST http://localhost:8000/api/login/ \
  -H "Content-Type: application/json" \
  -d '{"username": "testuser", "password": "Test123!@#"}' \
  -c cookies.txt

# Enroll face (replace with actual image paths)
curl -X POST http://localhost:8000/api/profile/enroll_face/ \
  -b cookies.txt \
  -F "images=@face1.jpg" \
  -F "images=@face2.jpg"

# Verify
curl -X POST http://localhost:8000/api/profile/verify_face/ \
  -b cookies.txt \
  -F "selfie=@selfie.jpg"
```

## AWS Cost Estimation

### Free Tier (First 12 months)
- **Rekognition**: 5,000 images/month free
- **S3**: 5GB storage, 20,000 GET requests, 2,000 PUT requests

### After Free Tier
- **Rekognition**: $1 per 1,000 face operations
- **S3 Storage**: $0.023 per GB/month
- **S3 Requests**: $0.005 per 1,000 PUT, $0.0004 per 1,000 GET

**Example**: 100 users with 3 photos each, 10 verifications/user/month:
- Storage: 300 images × 500KB = 150MB ≈ $0.003/month
- Face indexing: 300 images = $0.30 (one-time)
- Verifications: 1,000 operations = $1/month
- **Total**: ~$1.30/month

## Troubleshooting

### Issue: "No module named 'dotenv'"

```bash
pip install python-dotenv
```

### Issue: "Collection already exists"

```python
python manage.py shell
from verification.services import AWSRekognitionService
s = AWSRekognitionService()
s.rekognition_client.delete_collection(CollectionId='face-verification-collection')
exit()
python manage.py setup_aws
```

### Issue: "Access Denied" on S3

Check IAM policy includes:
```json
{
    "Effect": "Allow",
    "Action": [
        "s3:PutObject",
        "s3:GetObject",
        "s3:DeleteObject",
        "s3:CreateBucket"
    ],
    "Resource": "*"
}
```

### Issue: "No face detected"

Image requirements:
- Clear, front-facing photo
- Good lighting
- Single person
- Face visible and unobstructed
- Minimum 80×80 pixels
- JPEG or PNG format

### Issue: Port 8000 already in use

```bash
# Use different port
python manage.py runserver 8080

# Or kill process using port 8000
lsof -ti:8000 | xargs kill -9
```

## Production Deployment

### Using Gunicorn + Nginx

```bash
# Install gunicorn
pip install gunicorn

# Run
gunicorn face_verification_project.wsgi:application --bind 0.0.0.0:8000
```

### Environment Variables for Production

```env
DEBUG=False
ALLOWED_HOSTS=yourdomain.com,www.yourdomain.com
SECRET_KEY=your-production-secret-key-here
DATABASE_URL=postgres://user:password@host:5432/dbname
```

### Security Checklist

- [ ] Set `DEBUG=False`
- [ ] Use strong `SECRET_KEY`
- [ ] Configure `ALLOWED_HOSTS`
- [ ] Use HTTPS
- [ ] Enable CORS properly
- [ ] Use PostgreSQL instead of SQLite
- [ ] Set up regular database backups
- [ ] Enable AWS CloudWatch logging
- [ ] Set up AWS CloudTrail
- [ ] Use AWS Secrets Manager for credentials
- [ ] Enable S3 bucket encryption
- [ ] Set up rate limiting
- [ ] Add CSRF protection
- [ ] Configure Content Security Policy

## Next Steps

1. **Customize UI**: Edit `templates/index.html`
2. **Add Features**: Implement liveness detection
3. **Mobile App**: Build with React Native or Flutter
4. **Analytics**: Add user analytics dashboard
5. **Monitoring**: Set up AWS CloudWatch alerts
6. **Backup**: Configure automated database backups
7. **Testing**: Add unit and integration tests
8. **Documentation**: Add API documentation with Swagger

## Resources

- [Django Documentation](https://docs.djangoproject.com/)
- [AWS Rekognition Docs](https://docs.aws.amazon.com/rekognition/)
- [Django REST Framework](https://www.django-rest-framework.org/)
- [Boto3 Documentation](https://boto3.amazonaws.com/v1/documentation/api/latest/index.html)

## Support

For issues:
1. Check this guide first
2. Review AWS Rekognition limits
3. Check Django logs: `tail -f django.log`
4. Check AWS CloudWatch logs
5. Create a GitHub issue with error details
