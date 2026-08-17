# Troubleshooting Guide

## Common Issues and Solutions

### 1. S3 Bucket Error: "404 Not Found"

**Error Message:**
```
S3 bucket check failed: An error occurred (404) when calling the HeadBucket operation: Not Found
```

**Solution:**
Run the AWS resources setup script:
```bash
python create_aws_resources.py
```

This will:
- Create the S3 bucket if it doesn't exist
- Create the Rekognition collection if it doesn't exist
- Enable bucket versioning
- Block public access (security)

**Alternative:** Run Django management command:
```bash
python manage.py setup_aws
```

---

### 2. Port Already in Use

**Error Message:**
```
Error: That port is already in use.
```

**Solutions:**

**Option 1:** Use a different port
```bash
python manage.py runserver 8080
```

**Option 2:** Find and kill the process
```bash
# macOS/Linux
lsof -ti:8000 | xargs kill -9

# Or manually
lsof -i:8000
kill -9 <PID>
```

**Option 3:** Check if server is already running
```bash
curl http://localhost:8000
# If it responds, the server is already running!
```

---

### 3. AWS Credentials Not Working

**Error Message:**
```
botocore.exceptions.ClientError: An error occurred (InvalidClientTokenId)
```

**Solution:**

1. Verify credentials in `.env` file:
```bash
cat .env
```

2. Check IAM user permissions:
   - Go to AWS Console → IAM → Users
   - Verify attached policies:
     - `AmazonRekognitionFullAccess`
     - `AmazonS3FullAccess`

3. Regenerate Access Keys if needed:
   - AWS Console → IAM → Users → Security Credentials
   - Create new access key
   - Update `.env` file

4. Test credentials:
```bash
python create_aws_resources.py
```

---

### 4. No Face Detected in Image

**Error Message:**
```
"No face detected in image"
```

**Requirements for good face detection:**

✅ **Image Quality:**
- Format: JPEG or PNG
- Size: 80×80 pixels minimum
- File size: < 5MB
- Resolution: Higher is better

✅ **Face Requirements:**
- Single person only
- Face clearly visible
- Front-facing
- No obstructions (hands, hair, masks)
- Eyes, nose, mouth visible

✅ **Lighting:**
- Well-lit environment
- No harsh shadows
- Brightness: 40-80% (neither too dark nor too bright)
- Avoid backlighting

✅ **Distance:**
- Face should occupy 20-40% of frame
- Not too close (< 1 foot)
- Not too far (> 6 feet)

✅ **Angle:**
- Face forward-facing
- Minimal tilt (< 15 degrees)
- Both eyes visible

**Test your image:**
```python
python manage.py shell
from verification.services import AWSRekognitionService
service = AWSRekognitionService()

with open('your_image.jpg', 'rb') as f:
    result = service.detect_faces(f.read())
    print(result)
```

---

### 5. Image Quality Too Low

**Error Messages:**
- `"Image brightness is not optimal"`
- `"Image is not sharp enough"`
- `"Face detection confidence is too low"`

**Solutions:**

1. **Brightness Issues:**
   - Use natural light or soft artificial light
   - Avoid direct sunlight (causes harsh shadows)
   - Avoid very dark rooms
   - Target brightness: 40-80%

2. **Sharpness Issues:**
   - Keep camera steady (use timer or tripod)
   - Clean camera lens
   - Focus properly before taking photo
   - Increase lighting (cameras need light to focus)
   - Use higher quality camera

3. **Confidence Issues:**
   - Retake photo with better conditions
   - Ensure face is clearly visible
   - Remove obstructions
   - Face camera directly

---

### 6. Multiple Faces Detected

**Error Message:**
```
"Multiple faces detected. Please upload image with single face"
```

**Solution:**
- Take photo with only one person in frame
- Crop image to show only one face
- Ensure no partial faces visible in background

---

### 7. 403 Forbidden Error on Face Verification

**Error Message:**
```
POST /api/profile/verify_face/ HTTP/1.1" 403 45
```

**Possible Causes:**

1. **CSRF Token Missing:**
   - Session-based authentication requires CSRF token
   - API client not sending CSRF token

2. **User Not Authenticated:**
   - User session expired
   - User not logged in

**Solutions:**

**Option 1: Include CSRF token in request (Recommended for browser/session-based)**
```javascript
// Get CSRF token from cookie
function getCookie(name) {
    let cookieValue = null;
    if (document.cookie && document.cookie !== '') {
        const cookies = document.cookie.split(';');
        for (let i = 0; i < cookies.length; i++) {
            const cookie = cookies[i].trim();
            if (cookie.substring(0, name.length + 1) === (name + '=')) {
                cookieValue = decodeURIComponent(cookie.substring(name.length + 1));
                break;
            }
        }
    }
    return cookieValue;
}

const csrftoken = getCookie('csrftoken');

// Include in fetch request
fetch('/api/profile/verify_face/', {
    method: 'POST',
    headers: {
        'X-CSRFToken': csrftoken,
        'Content-Type': 'multipart/form-data'
    },
    credentials: 'include',
    body: formData
});
```

**Option 2: Use Token-Based Authentication (Better for APIs)**

Add to `settings.py`:
```python
REST_FRAMEWORK = {
    'DEFAULT_AUTHENTICATION_CLASSES': [
        'rest_framework.authentication.TokenAuthentication',
    ],
}

INSTALLED_APPS = [
    ...
    'rest_framework.authtoken',
]
```

Then run:
```bash
python manage.py migrate
python manage.py drf_create_token <username>
```

Include token in requests:
```bash
curl -X POST http://localhost:8000/api/profile/verify_face/ \
  -H "Authorization: Token YOUR_TOKEN_HERE" \
  -F "selfie=@photo.jpg"
```

**Option 3: Check authentication status**
```bash
# Test if user is authenticated
curl -X GET http://localhost:8000/api/profile/ \
  --cookie "sessionid=YOUR_SESSION_ID"
```

**Option 4: Verify login first**
```bash
# Login to get session cookie
curl -X POST http://localhost:8000/api/login/ \
  -H "Content-Type: application/json" \
  -d '{"username": "testuser", "password": "Test123!"}'
  
# Then use the session for subsequent requests
```

**Quick Debug Steps:**
1. Check if user is logged in: `/api/profile/`
2. Verify CSRF_TRUSTED_ORIGINS in settings.py includes your origin
3. Ensure credentials: 'include' in fetch requests
4. Check browser console for CSRF errors

---

### 8. Face Verification Failed

**Error Message:**
```
"Face verification failed - no match found"
```

**Possible Causes:**

1. **User hasn't enrolled:**
   - Ensure user has completed face enrollment first
   - Check admin panel: User Profile → is_face_registered

2. **Different person:**
   - Selfie is of a different person than enrolled photos
   - System is working correctly (security feature)

3. **Poor quality selfie:**
   - Selfie doesn't meet quality requirements
   - Retake with better lighting/angle

4. **Threshold too strict:**
   - Default similarity threshold: 80%
   - If legitimate user fails, adjust in `services.py`:
   ```python
   def search_face_by_image(self, image_bytes, threshold=70):  # Lower threshold
   ```

---

### 9. Database Errors

**Error Message:**
```
django.db.utils.OperationalError: no such table
```

**Solution:**
```bash
# Create migrations
python manage.py makemigrations

# Apply migrations
python manage.py migrate

# Verify
python manage.py showmigrations
```

---

### 10. Static Files Not Loading

**Error:** CSS/JS not loading on web page

**Solution:**
```bash
# Collect static files
python manage.py collectstatic

# Or run in DEBUG mode (automatic static serving)
DEBUG=True in .env
```

---

### 11. CORS Errors

**Error Message (in browser console):**
```
Access to fetch at 'http://localhost:8000/api/' from origin 'http://localhost:3000' 
has been blocked by CORS policy
```

**Solution:**

1. Add origin to `settings.py`:
```python
CORS_ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://your-frontend-domain.com",
]
```

2. For development (allow all):
```python
CORS_ALLOW_ALL_ORIGINS = True  # Only in development!
```

---

### 12. Django Admin Not Accessible

**Error:** Can't login to http://localhost:8000/admin

**Solution:**
```bash
# Create superuser
python manage.py createsuperuser

# Follow prompts:
Username: admin
Email: admin@example.com
Password: ********
```

---

### 13. Module Not Found Errors

**Error Message:**
```
ModuleNotFoundError: No module named 'boto3'
```

**Solution:**
```bash
# Activate virtual environment
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Verify installation
pip list | grep boto3
```

---

### 14. Environment Variables Not Loading

**Error:** Settings show default values instead of .env values

**Solution:**

1. Verify `.env` file exists:
```bash
ls -la .env
```

2. Check file contents:
```bash
cat .env
```

3. Ensure no spaces around `=`:
```
AWS_ACCESS_KEY_ID=AKIA...  ✅ Correct
AWS_ACCESS_KEY_ID = AKIA... ❌ Wrong (spaces)
```

4. Restart server after .env changes:
```bash
# Stop server (Ctrl+C)
python manage.py runserver
```

---

### 15. AWS Region Issues

**Error:** Resources in wrong region

**Solution:**

1. Check region in `.env`:
```
AWS_REGION=us-east-1
```

2. Verify resources are in same region:
   - S3 bucket region
   - Rekognition collection region
   - IAM user region (global, but check service endpoints)

3. Common regions:
   - `us-east-1` - US East (N. Virginia)
   - `us-west-2` - US West (Oregon)
   - `eu-west-1` - Europe (Ireland)
   - `ap-southeast-1` - Asia Pacific (Singapore)

---

### 16. Permission Denied Errors

**Error:** Can't write to media/staticfiles directories

**Solution:**
```bash
# Create directories
mkdir -p media staticfiles

# Set permissions (macOS/Linux)
chmod -R 755 media staticfiles

# Or run with sudo (not recommended)
sudo python manage.py runserver
```

---

## Testing Checklist

Before reporting an issue, verify:

- [ ] Virtual environment is activated
- [ ] Dependencies are installed (`pip list`)
- [ ] `.env` file exists and is configured
- [ ] AWS credentials are valid
- [ ] S3 bucket and Rekognition collection exist
- [ ] Database migrations are applied
- [ ] Server is running (`curl http://localhost:8000`)
- [ ] Images meet quality requirements
- [ ] User has enrolled face before verification

---

## Getting Help

### Check Logs

**Django logs:**
```bash
python manage.py runserver
# Watch console output for errors
```

**AWS CloudWatch logs:**
- Go to AWS Console → CloudWatch → Logs
- Check Rekognition and S3 logs

### Debug Mode

Enable detailed error messages:
```python
# settings.py
DEBUG = True
```

**Warning:** Never use `DEBUG=True` in production!

### Test AWS Connection

```bash
python create_aws_resources.py
```

### Test API

```bash
python test_api.py
```

### Manual API Test

```bash
# Test registration
curl -X POST http://localhost:8000/api/register/ \
  -H "Content-Type: application/json" \
  -d '{
    "username": "testuser",
    "email": "test@example.com",
    "password": "Test123!",
    "password_confirm": "Test123!"
  }'
```

---

## Still Having Issues?

1. **Read the docs:**
   - README.md
   - SETUP_GUIDE.md
   - API_DOCUMENTATION.md

2. **Check AWS Status:**
   - https://status.aws.amazon.com/

3. **Verify IAM Permissions:**
   - Required policies: AmazonRekognitionFullAccess, AmazonS3FullAccess

4. **Check AWS Limits:**
   - Free tier: 5,000 operations/month
   - Rate limits: Check AWS console

5. **Clean Start:**
   ```bash
   # Remove database
   rm db.sqlite3
   
   # Remove migrations
   rm -rf verification/migrations/
   
   # Recreate
   python manage.py makemigrations verification
   python manage.py migrate
   python manage.py createsuperuser
   ```

---

## Quick Fixes Summary

| Issue | Quick Fix |
|-------|-----------|
| Port in use | `python manage.py runserver 8080` |
| S3 not found | `python create_aws_resources.py` |
| No face detected | Better lighting, clear photo, single person |
| Module not found | `pip install -r requirements.txt` |
| Migrations error | `python manage.py migrate` |
| Can't login admin | `python manage.py createsuperuser` |
| CORS error | Add origin to `CORS_ALLOWED_ORIGINS` |
| Verification failed | Check if face is enrolled first |

---

**Need more help?** Check the comprehensive documentation in README.md and SETUP_GUIDE.md!
