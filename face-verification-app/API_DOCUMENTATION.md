# API Documentation

Base URL: `http://localhost:8000/api/`

## Authentication

The API uses session-based authentication. After login, subsequent requests should include the session cookie.

---

## Endpoints

### 1. User Registration

**Endpoint**: `POST /api/register/`

**Description**: Register a new user account

**Request Body**:
```json
{
    "username": "string",
    "email": "string",
    "password": "string",
    "password_confirm": "string",
    "first_name": "string (optional)",
    "last_name": "string (optional)"
}
```

**Response (201 Created)**:
```json
{
    "success": true,
    "message": "User registered successfully",
    "user_id": 1,
    "username": "john_doe"
}
```

**Response (400 Bad Request)**:
```json
{
    "username": ["A user with that username already exists."],
    "password": ["Passwords do not match"]
}
```

**Example**:
```bash
curl -X POST http://localhost:8000/api/register/ \
  -H "Content-Type: application/json" \
  -d '{
    "username": "john_doe",
    "email": "john@example.com",
    "password": "SecurePass123!",
    "password_confirm": "SecurePass123!",
    "first_name": "John",
    "last_name": "Doe"
  }'
```

---

### 2. User Login

**Endpoint**: `POST /api/login/`

**Description**: Authenticate user and create session

**Request Body**:
```json
{
    "username": "string",
    "password": "string"
}
```

**Response (200 OK)**:
```json
{
    "success": true,
    "message": "Login successful",
    "user": {
        "id": 1,
        "username": "john_doe",
        "email": "john@example.com"
    }
}
```

**Response (401 Unauthorized)**:
```json
{
    "success": false,
    "message": "Invalid credentials"
}
```

**Example**:
```bash
curl -X POST http://localhost:8000/api/login/ \
  -H "Content-Type: application/json" \
  -d '{"username": "john_doe", "password": "SecurePass123!"}' \
  -c cookies.txt
```

---

### 3. Face Enrollment

**Endpoint**: `POST /api/profile/enroll_face/`

**Authentication**: Required (session cookie)

**Description**: Upload face images to register user's face

**Request**: `multipart/form-data`
- `images`: Array of image files (1-5 images)

**Response (201 Created)**:
```json
{
    "success": true,
    "message": "3 face(s) enrolled successfully",
    "enrolled_images": [
        {
            "id": 1,
            "face_id": "b7e8c5d4-1234-5678-9abc-def012345678"
        },
        {
            "id": 2,
            "face_id": "c8f9d6e5-2345-6789-0bcd-ef1234567890"
        }
    ],
    "errors": null
}
```

**Response (400 Bad Request)**:
```json
{
    "success": false,
    "message": "No images could be enrolled",
    "errors": [
        "Image 1: No face detected in image",
        "Image 2: Image is not sharp enough"
    ]
}
```

**Image Requirements**:
- Format: JPEG or PNG
- Size: 80×80 pixels minimum, 5MB maximum
- Single face per image
- Good lighting (brightness 40-80%)
- Sharp image (sharpness > 50%)
- Face detection confidence > 90%

**Example**:
```bash
curl -X POST http://localhost:8000/api/profile/enroll_face/ \
  -b cookies.txt \
  -F "images=@photo1.jpg" \
  -F "images=@photo2.jpg" \
  -F "images=@photo3.jpg"
```

---

### 4. Face Verification

**Endpoint**: `POST /api/profile/verify_face/`

**Authentication**: Required (session cookie)

**Description**: Verify user identity using a selfie

**Request**: `multipart/form-data`
- `selfie`: Image file

**Response (200 OK - Verified)**:
```json
{
    "success": true,
    "verified": true,
    "message": "Face verified successfully",
    "similarity": 98.5,
    "confidence": 99.9
}
```

**Response (401 Unauthorized - Not Verified)**:
```json
{
    "success": false,
    "verified": false,
    "message": "Face verification failed - no match found"
}
```

**Response (400 Bad Request)**:
```json
{
    "success": false,
    "message": "No face enrolled for this user"
}
```

**Verification Thresholds**:
- Similarity threshold: 80%
- Confidence threshold: 90%

**Example**:
```bash
curl -X POST http://localhost:8000/api/profile/verify_face/ \
  -b cookies.txt \
  -F "selfie=@my_selfie.jpg"
```

---

### 5. Verification History

**Endpoint**: `GET /api/profile/verification_history/`

**Authentication**: Required (session cookie)

**Description**: Get recent verification attempts (last 20)

**Response (200 OK)**:
```json
[
    {
        "id": 15,
        "status": "success",
        "confidence": 99.9,
        "similarity": 98.5,
        "timestamp": "2026-06-17T10:30:45.123456Z",
        "error_message": null
    },
    {
        "id": 14,
        "status": "failed",
        "confidence": null,
        "similarity": null,
        "timestamp": "2026-06-17T09:15:22.654321Z",
        "error_message": "No matching face found"
    }
]
```

**Status Values**:
- `success`: Face verified successfully
- `failed`: Face verification failed (no match or wrong user)
- `error`: Technical error during verification

**Example**:
```bash
curl -X GET http://localhost:8000/api/profile/verification_history/ \
  -b cookies.txt
```

---

## Error Codes

| Status Code | Description |
|-------------|-------------|
| 200 | Success |
| 201 | Resource created |
| 400 | Bad request (validation error) |
| 401 | Unauthorized (invalid credentials or not logged in) |
| 403 | Forbidden (no permission) |
| 404 | Not found |
| 500 | Internal server error |

---

## Common Error Messages

### Face Enrollment Errors

| Error | Cause | Solution |
|-------|-------|----------|
| "No face detected in image" | No face found | Use clear front-facing photo |
| "Multiple faces detected" | More than one person | Use photo with single person |
| "Image brightness is not optimal" | Too dark/bright | Improve lighting |
| "Image is not sharp enough" | Blurry image | Use higher quality camera |
| "Face detection confidence is too low" | Unclear face | Take clearer photo |
| "Only JPEG and PNG formats are supported" | Wrong format | Convert to JPEG/PNG |
| "Image dimensions must be at least 80x80 pixels" | Too small | Use higher resolution |
| "Image size must be less than 5MB" | File too large | Compress image |
| "Failed to upload to S3" | AWS error | Check AWS credentials |

### Face Verification Errors

| Error | Cause | Solution |
|-------|-------|----------|
| "No face enrolled for this user" | User hasn't enrolled | Enroll face first |
| "Face verification failed" | No match found | Try different photo/lighting |
| "Face matched but to different user" | Security issue | Contact admin |

---

## Rate Limits

For production, consider implementing rate limits:
- Registration: 5 per hour per IP
- Login: 10 per hour per IP
- Face enrollment: 10 per day per user
- Face verification: 100 per day per user

---

## Testing with Postman

### Import Collection

1. Create new Postman collection
2. Add requests for each endpoint
3. Use environment variables:
   - `base_url`: `http://localhost:8000`
   - `username`: your test username
   - `password`: your test password

### Authentication Flow

1. Register → Save `user_id`
2. Login → Save session cookie
3. Enroll face → Upload images
4. Verify face → Test with selfie
5. Check history → View logs

---

## Security Best Practices

### For API Clients

1. **HTTPS Only**: Always use HTTPS in production
2. **Secure Storage**: Never store passwords in plain text
3. **Session Management**: Implement proper session timeout
4. **CSRF Protection**: Include CSRF token in requests
5. **Input Validation**: Validate all inputs on client side
6. **Error Handling**: Don't expose sensitive info in errors

### For Server

1. **Rate Limiting**: Implement request throttling
2. **CORS**: Configure allowed origins
3. **Authentication**: Use JWT or OAuth2 for API-only apps
4. **Logging**: Log all authentication attempts
5. **Monitoring**: Set up alerts for suspicious activity

---

## WebSocket Support (Future)

For real-time verification updates:

```javascript
const ws = new WebSocket('ws://localhost:8000/ws/verification/');

ws.onmessage = (event) => {
    const data = JSON.parse(event.data);
    console.log('Verification status:', data);
};
```

---

## Sample Integration (JavaScript)

```javascript
class FaceVerificationAPI {
    constructor(baseURL = 'http://localhost:8000/api') {
        this.baseURL = baseURL;
    }

    async register(userData) {
        const response = await fetch(`${this.baseURL}/register/`, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify(userData)
        });
        return await response.json();
    }

    async login(username, password) {
        const response = await fetch(`${this.baseURL}/login/`, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            credentials: 'include',
            body: JSON.stringify({username, password})
        });
        return await response.json();
    }

    async enrollFace(images) {
        const formData = new FormData();
        images.forEach(img => formData.append('images', img));

        const response = await fetch(`${this.baseURL}/profile/enroll_face/`, {
            method: 'POST',
            credentials: 'include',
            body: formData
        });
        return await response.json();
    }

    async verifyFace(selfie) {
        const formData = new FormData();
        formData.append('selfie', selfie);

        const response = await fetch(`${this.baseURL}/profile/verify_face/`, {
            method: 'POST',
            credentials: 'include',
            body: formData
        });
        return await response.json();
    }

    async getHistory() {
        const response = await fetch(`${this.baseURL}/profile/verification_history/`, {
            credentials: 'include'
        });
        return await response.json();
    }
}

// Usage
const api = new FaceVerificationAPI();

// Register and enroll
await api.register({
    username: 'john',
    email: 'john@example.com',
    password: 'Pass123!',
    password_confirm: 'Pass123!'
});

await api.login('john', 'Pass123!');

const images = [file1, file2, file3]; // File objects
await api.enrollFace(images);

// Verify
const selfie = document.getElementById('selfie').files[0];
const result = await api.verifyFace(selfie);
console.log('Verified:', result.verified);
```

---

## Support

For API issues:
- Check response status codes
- Review error messages
- Verify authentication
- Check AWS CloudWatch logs
- Test with curl first before client integration
