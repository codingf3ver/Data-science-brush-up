# Architecture Documentation

## System Overview

The Face Verification Application is a Django-based web application that provides secure user authentication through facial recognition, leveraging AWS Rekognition for AI-powered face detection and matching, and AWS S3 for secure image storage.

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                         Client Layer                             │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │ Web Browser  │  │ Mobile App   │  │   API Client │          │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘          │
│         │                  │                  │                   │
│         └──────────────────┴──────────────────┘                  │
│                            │                                      │
└────────────────────────────┼──────────────────────────────────────┘
                             │ HTTP/HTTPS
┌────────────────────────────┼──────────────────────────────────────┐
│                            │  Django Application Layer             │
│                            ▼                                       │
│  ┌────────────────────────────────────────────────────┐          │
│  │              URL Router                            │          │
│  └──────────────────┬────────────────┬────────────────┘          │
│                     │                │                            │
│         ┌───────────▼─────┐  ┌──────▼──────────┐                │
│         │  Authentication  │  │  Verification   │                │
│         │     Views        │  │      Views      │                │
│         └────────┬─────────┘  └──────┬──────────┘                │
│                  │                    │                            │
│         ┌────────▼────────────────────▼──────────┐               │
│         │      Business Logic Layer               │               │
│         │  ┌──────────────────────────────────┐  │               │
│         │  │ AWSRekognitionService            │  │               │
│         │  └──────────────────────────────────┘  │               │
│         └──────────┬───────────────┬──────────────┘               │
│                    │               │                              │
│         ┌──────────▼─────┐  ┌─────▼──────────┐                  │
│         │  Models/ORM    │  │   Serializers  │                  │
│         └──────┬─────────┘  └────────────────┘                  │
│                │                                                  │
└────────────────┼──────────────────────────────────────────────────┘
                 │
┌────────────────┼──────────────────────────────────────────────────┐
│                ▼   Data Layer                                     │
│  ┌────────────────────────┐                                      │
│  │  SQLite / PostgreSQL   │                                      │
│  │  - Users               │                                      │
│  │  - UserProfiles        │                                      │
│  │  - FaceImages          │                                      │
│  │  - VerificationLogs    │                                      │
│  └────────────────────────┘                                      │
└───────────────────────────────────────────────────────────────────┘

┌───────────────────────────────────────────────────────────────────┐
│                    AWS Cloud Services                             │
│  ┌────────────────────┐         ┌──────────────────┐            │
│  │  AWS Rekognition   │         │     AWS S3       │            │
│  │  - Face Detection  │         │  - Image Storage │            │
│  │  - Face Matching   │         │  - Encryption    │            │
│  │  - Collection Mgmt │         │  - Access Control│            │
│  └────────────────────┘         └──────────────────┘            │
└───────────────────────────────────────────────────────────────────┘
```

## Component Details

### 1. Client Layer

**Web Browser**
- Single-page HTML/CSS/JavaScript interface
- Handles image capture/upload
- Communicates via REST API

**Mobile App** (Future)
- Native Android/iOS apps
- React Native or Flutter implementation
- Camera integration for selfies

**API Clients**
- Third-party integrations
- Programmatic access to verification services

### 2. Django Application Layer

#### URL Router (`urls.py`)
Routes incoming requests to appropriate views:
- `/` → Web interface
- `/admin/` → Django admin panel
- `/api/register/` → User registration
- `/api/login/` → User authentication
- `/api/profile/enroll_face/` → Face enrollment
- `/api/profile/verify_face/` → Face verification

#### Views (`views.py`)
Handle HTTP requests and responses:
- `register_user`: User registration logic
- `login_user`: Authentication logic
- `UserProfileViewSet`: User profile management
- `enroll_face`: Face enrollment endpoint
- `verify_face`: Face verification endpoint
- `verification_history`: Log retrieval

#### Serializers (`serializers.py`)
Data validation and transformation:
- `UserRegistrationSerializer`: Validates registration data
- `FaceEnrollmentSerializer`: Validates uploaded images
- `FaceVerificationSerializer`: Validates selfie images
- `UserProfileSerializer`: User profile data
- `VerificationLogSerializer`: Verification log data

### 3. Business Logic Layer

#### AWSRekognitionService (`services.py`)
Core service handling AWS operations:

**Methods:**
- `create_collection()`: Initialize Rekognition collection
- `upload_to_s3()`: Upload images to S3
- `detect_faces()`: Detect and validate faces in images
- `index_face()`: Add face to Rekognition collection
- `search_face_by_image()`: Match face against collection
- `delete_face()`: Remove face from collection
- `delete_from_s3()`: Remove image from S3

**Quality Checks:**
- Brightness validation (40-80%)
- Sharpness check (>50%)
- Face confidence (>90%)
- Single face detection
- Minimum dimensions (80×80px)

### 4. Data Models

#### UserProfile
```python
user (OneToOne → User)
face_id (CharField)              # AWS Rekognition Face ID
is_face_registered (Boolean)
created_at (DateTime)
updated_at (DateTime)
```

#### FaceImage
```python
user_profile (ForeignKey)
image (ImageField)               # Local reference
s3_key (CharField)              # S3 object key
uploaded_at (DateTime)
is_primary (Boolean)
```

#### VerificationLog
```python
user_profile (ForeignKey)
status (CharField)              # success/failed/error
confidence (Float)
similarity (Float)
timestamp (DateTime)
error_message (TextField)
```

## Data Flow

### Face Enrollment Flow

```
1. User uploads images
   ↓
2. Django receives multipart form data
   ↓
3. Validate image format/size
   ↓
4. AWS Rekognition: Detect faces
   ↓
5. Check face quality
   ↓
6. Upload to S3
   ↓
7. AWS Rekognition: Index face
   ↓
8. Store face_id in database
   ↓
9. Return success response
```

### Face Verification Flow

```
1. User takes selfie
   ↓
2. Django receives image
   ↓
3. Validate image
   ↓
4. AWS Rekognition: Detect face
   ↓
5. AWS Rekognition: Search face in collection
   ↓
6. Compare face_id with user's stored face_id
   ↓
7. Log verification attempt
   ↓
8. Return verification result (verified/failed)
```

## Security Architecture

### Authentication Flow

```
1. User registers → Password hashed (PBKDF2)
   ↓
2. User logs in → Session created
   ↓
3. Session cookie stored
   ↓
4. Subsequent requests → Cookie validates session
   ↓
5. Session expires → Re-authentication required
```

### Data Security

**Django Level:**
- CSRF protection enabled
- Password hashing (PBKDF2-SHA256)
- SQL injection protection (ORM)
- XSS protection (template escaping)
- Session security

**AWS Level:**
- IAM role-based access
- S3 bucket encryption
- VPC isolation (production)
- CloudTrail logging
- KMS encryption keys

**Network Level:**
- HTTPS only (production)
- CORS configuration
- Rate limiting
- Request validation

## Scaling Architecture

### Current (Development)
```
Single Server
├── Django Application
├── SQLite Database
└── AWS Services (managed)
```

### Production (Recommended)
```
Load Balancer (ALB)
├── Application Server 1 (EC2/ECS)
│   └── Django + Gunicorn
├── Application Server 2 (EC2/ECS)
│   └── Django + Gunicorn
└── Application Server N (Auto-scaled)

Database Layer
└── PostgreSQL (RDS)
    ├── Primary
    └── Read Replica(s)

Cache Layer
└── Redis (ElastiCache)
    └── Session storage + API cache

Static/Media Files
└── CloudFront CDN
    └── S3 Origin

Background Tasks
└── Celery Workers
    └── SQS Queue
```

### Horizontal Scaling Strategy

1. **Application Servers**
   - Auto-scaling group (2-10 instances)
   - Load balancer distribution
   - Stateless application design

2. **Database**
   - RDS with read replicas
   - Connection pooling
   - Query optimization

3. **Caching**
   - Redis for sessions
   - API response caching
   - CDN for static assets

4. **AWS Services**
   - Rekognition auto-scales
   - S3 scales automatically
   - Lambda for async tasks

## Performance Optimization

### Database Optimization
- Index on `face_id` (UserProfile)
- Index on `user_profile_id` (FaceImage)
- Index on `timestamp` (VerificationLog)
- Pagination for history queries
- Select_related/prefetch_related for joins

### API Optimization
- Response compression
- Image optimization before S3 upload
- Async AWS operations (future)
- Request throttling
- Cache verification results (short TTL)

### AWS Optimization
- Use same region for all services
- Batch operations where possible
- Lifecycle policies for S3 (archive old images)
- CloudFront for image delivery

## Monitoring & Observability

### Application Metrics
- Request rate
- Response time
- Error rate
- Active sessions

### Business Metrics
- Registrations/day
- Enrollments/day
- Verification attempts/day
- Success rate
- Failed verification reasons

### AWS Metrics
- Rekognition API latency
- S3 upload/download times
- Rekognition error rate
- S3 storage usage

### Logging
- Application logs (Django)
- Access logs (nginx/ALB)
- AWS CloudWatch logs
- Error tracking (Sentry)

## Disaster Recovery

### Backup Strategy
- Database: Daily automated backups (RDS)
- S3: Versioning enabled
- Configuration: Version control (Git)
- Rekognition: Face metadata backup

### Recovery Plan
1. Database corruption → Restore from RDS backup
2. S3 data loss → Restore from versioned objects
3. Rekognition collection loss → Rebuild from FaceImage records
4. Application failure → Deploy from Git + Docker

## Technology Stack Summary

| Layer | Technology | Purpose |
|-------|-----------|---------|
| Backend | Django 6.0 | Web framework |
| API | Django REST Framework | REST API |
| Database | SQLite (dev) / PostgreSQL (prod) | Data persistence |
| Face Recognition | AWS Rekognition | Face detection/matching |
| Storage | AWS S3 | Image storage |
| Authentication | Django Auth | User authentication |
| Deployment | Docker / Gunicorn | Application serving |
| Cache | Redis (prod) | Session/data caching |
| Queue | Celery + SQS (future) | Async tasks |
| Frontend | HTML/CSS/JavaScript | Web interface |

## Future Architecture Enhancements

1. **Microservices**
   - Separate face verification service
   - Dedicated authentication service
   - Image processing service

2. **Event-Driven**
   - SNS/SQS for async processing
   - Webhook notifications
   - Real-time updates via WebSockets

3. **Multi-Region**
   - Global load balancing
   - Regional data residency
   - Disaster recovery failover

4. **AI/ML Pipeline**
   - Custom face embedding models
   - Liveness detection
   - Fraud detection
   - Analytics pipeline
