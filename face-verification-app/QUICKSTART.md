# Quick Start Guide - 5 Minutes ⚡

## Prerequisites
- Python 3.12+ installed
- AWS account (free tier works)
- 5 minutes of your time

## Step 1: Run the Setup Script

```bash
cd face-verification-app
./run.sh
```

That's it! The script will:
- ✅ Create virtual environment
- ✅ Install all dependencies
- ✅ Create .env file from template
- ✅ Run database migrations
- ✅ Prompt for admin user creation
- ✅ Setup AWS resources
- ✅ Start the development server

## Step 2: Configure AWS (Required)

If the script stops and asks you to configure AWS credentials, do this:

1. **Get AWS Credentials**:
   - Login to AWS Console
   - Go to IAM → Users → Create User
   - Attach policies: `AmazonRekognitionFullAccess`, `AmazonS3FullAccess`
   - Create Access Key → Copy credentials

2. **Edit .env file**:
   ```bash
   nano .env
   ```
   
   Update these lines:
   ```
   AWS_ACCESS_KEY_ID=your_access_key_here
   AWS_SECRET_ACCESS_KEY=your_secret_key_here
   AWS_STORAGE_BUCKET_NAME=your-unique-bucket-name
   ```

3. **Run again**:
   ```bash
   ./run.sh
   ```

## Step 3: Use the Application

Open your browser: **http://localhost:8000**

### Try it:
1. **Register** a new account
2. **Login** with your credentials
3. **Enroll Face**: Upload 2-3 clear photos of your face
4. **Verify**: Take a selfie to verify your identity

### Admin Panel:
- URL: **http://localhost:8000/admin**
- View users, images, verification logs

## Manual Setup (if script doesn't work)

```bash
# 1. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Setup environment
cp .env.example .env
# Edit .env with your AWS credentials

# 4. Initialize database
python manage.py makemigrations
python manage.py migrate

# 5. Create admin user
python manage.py createsuperuser

# 6. Setup AWS resources
python manage.py setup_aws

# 7. Run server
python manage.py runserver
```

## Test with API

```bash
# Test script
python test_api.py

# Or manual curl test
curl -X POST http://localhost:8000/api/register/ \
  -H "Content-Type: application/json" \
  -d '{
    "username": "testuser",
    "email": "test@example.com",
    "password": "Test123!",
    "password_confirm": "Test123!"
  }'
```

## Troubleshooting

**Port 8000 in use?**
```bash
python manage.py runserver 8080
```

**AWS errors?**
- Check credentials in .env
- Verify IAM permissions
- Check AWS region (default: us-east-1)

**No face detected?**
- Use clear, front-facing photo
- Good lighting
- Single person only
- Face should fill ~30% of frame

## What's Included

- ✅ User registration/login
- ✅ Face enrollment (1-5 photos)
- ✅ Face verification via selfie
- ✅ AWS Rekognition integration
- ✅ AWS S3 image storage
- ✅ Quality validation
- ✅ Verification history
- ✅ Admin dashboard
- ✅ REST API
- ✅ Beautiful web UI

## Next Steps

1. Read [README.md](README.md) for full documentation
2. Check [API_DOCUMENTATION.md](API_DOCUMENTATION.md) for API details
3. Review [ARCHITECTURE.md](ARCHITECTURE.md) for system design
4. See [SETUP_GUIDE.md](SETUP_GUIDE.md) for detailed setup

## Cost Estimate

**AWS Free Tier (first 12 months):**
- 5,000 Rekognition operations/month FREE
- 5GB S3 storage FREE
- Perfect for testing!

**After free tier:**
- ~$1-2/month for 100 users
- See README.md for detailed pricing

## Support

- 📖 Full docs in README.md
- 🔧 Issues? Check SETUP_GUIDE.md
- 🌐 API docs in API_DOCUMENTATION.md
- 🏗️ Architecture in ARCHITECTURE.md

---

**Ready? Let's go!**
```bash
./run.sh
```
