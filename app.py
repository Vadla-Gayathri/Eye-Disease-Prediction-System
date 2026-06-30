from flask import Flask, request, render_template, redirect, url_for, flash, session, jsonify
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy.exc import IntegrityError
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
import torch
import torchvision.transforms as transforms
from PIL import Image
import io
from datetime import datetime
import os
import google.generativeai as genai

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your_secret_key_here'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///eye_disease.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Configure Gemini API
GEMINI_API_KEY = 'AIzaSyD6aetkuzKPA4DUd_KsplSENPxZRASQvss'
genai.configure(api_key=GEMINI_API_KEY)

# Function to get a free model that supports generateContent
def get_available_model():
    try:
        models = genai.list_models()
        # Prioritize officially supported models for generateContent
        supported_models = [
            'models/gemini-2.5-flash',
            'models/gemini-2.5-flash-lite',
            'models/gemini-2.5-pro',
            'models/gemini-2.0-flash',
            'models/gemini-2.0-flash-lite'
        ]
        for model in models:
            if model.name in supported_models and 'generateContent' in model.supported_generation_methods:
                return model.name
        # Fallback to any model supporting generateContent
        for model in models:
            if 'generateContent' in model.supported_generation_methods:
                return model.name
        raise ValueError("No suitable model found that supports generateContent")
    except Exception as e:
        raise ValueError(f"Error listing models: {str(e)}")

# Initialize the model
model_name = get_available_model()
gemini_model = genai.GenerativeModel(model_name)
print(f"Using model: {model_name}")

db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# Define the model architecture (matching the saved model)
class FastEyeDiseaseNet(torch.nn.Module):
    def __init__(self, num_classes=4):
        super(FastEyeDiseaseNet, self).__init__()
        self.features = torch.nn.Sequential(
            torch.nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1),
            torch.nn.BatchNorm2d(16),
            torch.nn.ReLU(inplace=True),
            torch.nn.MaxPool2d(kernel_size=2, stride=2),
            torch.nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            torch.nn.BatchNorm2d(32),
            torch.nn.ReLU(inplace=True),
            torch.nn.MaxPool2d(kernel_size=2, stride=2),
            torch.nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            torch.nn.BatchNorm2d(64),
            torch.nn.ReLU(inplace=True),
            torch.nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = torch.nn.Sequential(
            torch.nn.Dropout(0.4),
            torch.nn.Linear(64 * 16 * 16, 128),
            torch.nn.ReLU(inplace=True),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

# Database Models
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(120), nullable=False)
    user_type = db.Column(db.String(20), nullable=False)  # 'patient', 'doctor', 'admin'
    
    # Relationships
    patient_profile = db.relationship('Patient', backref='user', uselist=False)
    doctor_profile = db.relationship('Doctor', backref='user', uselist=False)
    predictions = db.relationship('Prediction', backref='user', lazy=True)
    sent_messages = db.relationship('Message', foreign_keys='Message.sender_id', backref='sender', lazy=True)
    received_messages = db.relationship('Message', foreign_keys='Message.receiver_id', backref='receiver', lazy=True)

class Patient(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    first_name = db.Column(db.String(50), nullable=False)
    last_name = db.Column(db.String(50), nullable=False)
    date_of_birth = db.Column(db.Date, nullable=False)
    phone = db.Column(db.String(20))
    address = db.Column(db.Text)

class Doctor(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    first_name = db.Column(db.String(50), nullable=False)
    last_name = db.Column(db.String(50), nullable=False)
    specialization = db.Column(db.String(100), nullable=False)
    license_number = db.Column(db.String(50), unique=True, nullable=False)
    phone = db.Column(db.String(20))

class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    image_path = db.Column(db.String(200), nullable=False)
    prediction = db.Column(db.String(50), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

class Message(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    sender_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    receiver_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    content = db.Column(db.Text, nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    read = db.Column(db.Boolean, default=False)

@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))

# Load the model
model = FastEyeDiseaseNet(num_classes=4)
model.load_state_dict(torch.load('best_eye_disease_model.pth', map_location=torch.device('cpu')))
model.eval()

# Define classes
classes = ['normal', 'diabetic_retinopathy', 'glaucoma', 'hypertensive_retinopathy']

# Transform for input image
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        # Check for admin login
        if username == 'admin' and password == 'admin123':
            admin = User.query.filter_by(username='admin').first()
            if not admin:
                admin = User(username='admin', email='admin@eyedisease.com', 
                           password='admin123', user_type='admin')
                db.session.add(admin)
                db.session.commit()
            login_user(admin)
            return redirect(url_for('admin_dashboard'))
        
        # Check for default doctor login
        if username == 'doctor' and password == 'doctor123':
            doctor = User.query.filter_by(username='doctor').first()
            if not doctor:
                doctor_user = User(username='doctor', email='doctor@eyedisease.com', 
                                password='doctor123', user_type='doctor')
                db.session.add(doctor_user)
                db.session.commit()
                
                doctor_profile = Doctor(
                    user_id=doctor_user.id,
                    first_name='John',
                    last_name='Smith',
                    specialization='Ophthalmology',
                    license_number='DOC123456',
                    phone='123-456-7890'
                )
                db.session.add(doctor_profile)
                db.session.commit()
            login_user(doctor)
            return redirect(url_for('doctor_dashboard'))
        
        user = User.query.filter_by(username=username).first()
        if user and user.password == password:
            login_user(user)
            if user.user_type == 'patient':
                return redirect(url_for('patient_dashboard'))
            elif user.user_type == 'doctor':
                return redirect(url_for('doctor_dashboard'))
        flash('Invalid username or password')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        user_type = request.form.get('user_type', 'patient')
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        
        print(f"Registration attempt - User Type: {user_type}, Username: {username}")
        
        # Check uniqueness for username and email
        if User.query.filter_by(username=username).first():
            flash('Username already exists')
            return redirect(url_for('register'))
        if User.query.filter_by(email=email).first():
            flash('Email already registered')
            return redirect(url_for('register'))

        user = User(username=username, email=email, password=password, user_type=user_type)
        db.session.add(user)
        try:
            db.session.commit()
        except IntegrityError:
            db.session.rollback()
            flash('Database error: username or email may already exist')
            return redirect(url_for('register'))
        
        print(f"Created user with ID: {user.id}, Type: {user.user_type}")
        
        if user_type == 'patient':
            first_name = request.form['first_name']
            last_name = request.form['last_name']
            date_of_birth = request.form['date_of_birth']
            phone = request.form['phone']
            address = request.form['address']
            
            # Handle empty date_of_birth
            if date_of_birth:
                patient = Patient(user_id=user.id, first_name=first_name, last_name=last_name,
                                date_of_birth=datetime.strptime(date_of_birth, '%Y-%m-%d').date(),
                                phone=phone, address=address)
            else:
                patient = Patient(user_id=user.id, first_name=first_name, last_name=last_name,
                                date_of_birth=None, phone=phone, address=address)
            db.session.add(patient)
            db.session.commit()
            
        elif user_type == 'doctor':
            first_name = request.form['first_name']
            last_name = request.form['last_name']
            specialization = request.form['specialization']
            license_number = request.form['license_number']
            phone = request.form['phone']
            
            doctor = Doctor(user_id=user.id, first_name=first_name, last_name=last_name,
                          specialization=specialization, license_number=license_number, phone=phone)
            db.session.add(doctor)
            db.session.commit()
            print(f"Created doctor profile for user: {username}")
        
        flash('Registration successful! Please login.')
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/register/patient', methods=['GET', 'POST'])
def register_patient():
    if request.method == 'POST':
        # Set user_type to patient for the registration
        user_type = 'patient'
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        
        print(f"Patient registration attempt - Username: {username}")
        
        # Check uniqueness for username and email
        if User.query.filter_by(username=username).first():
            flash('Username already exists')
            return redirect(url_for('register_patient'))
        if User.query.filter_by(email=email).first():
            flash('Email already registered')
            return redirect(url_for('register_patient'))

        user = User(username=username, email=email, password=password, user_type=user_type)
        db.session.add(user)
        try:
            db.session.commit()
        except IntegrityError:
            db.session.rollback()
            flash('Database error: username or email may already exist')
            return redirect(url_for('register_patient'))
        
        print(f"Created patient user with ID: {user.id}")
        
        first_name = request.form['first_name']
        last_name = request.form['last_name']
        date_of_birth = request.form['date_of_birth']
        phone = request.form['phone']
        address = request.form['address']
        
        # Handle empty date_of_birth
        if date_of_birth:
            patient = Patient(user_id=user.id, first_name=first_name, last_name=last_name,
                            date_of_birth=datetime.strptime(date_of_birth, '%Y-%m-%d').date(),
                            phone=phone, address=address)
        else:
            patient = Patient(user_id=user.id, first_name=first_name, last_name=last_name,
                            date_of_birth=None, phone=phone, address=address)
        db.session.add(patient)
        db.session.commit()
        
        flash('Registration successful! Please login.')
        return redirect(url_for('login'))
    return render_template('register_patient.html')

@app.route('/register/doctor', methods=['GET', 'POST'])
def register_doctor():
    if request.method == 'POST':
        # Set user_type to doctor for the registration
        user_type = 'doctor'
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        
        print(f"Doctor registration attempt - Username: {username}")
        
        # Check uniqueness for username and email
        if User.query.filter_by(username=username).first():
            flash('Username already exists')
            return redirect(url_for('register_doctor'))
        if User.query.filter_by(email=email).first():
            flash('Email already registered')
            return redirect(url_for('register_doctor'))

        user = User(username=username, email=email, password=password, user_type=user_type)
        db.session.add(user)
        try:
            db.session.commit()
        except IntegrityError:
            db.session.rollback()
            flash('Database error: username or email may already exist')
            return redirect(url_for('register_doctor'))
        
        print(f"Created doctor user with ID: {user.id}")
        
        first_name = request.form['first_name']
        last_name = request.form['last_name']
        specialization = request.form['specialization']
        license_number = request.form['license_number']
        phone = request.form['phone']
        
        doctor = Doctor(user_id=user.id, first_name=first_name, last_name=last_name,
                      specialization=specialization, license_number=license_number, phone=phone)
        db.session.add(doctor)
        db.session.commit()
        print(f"Created doctor profile for user: {username}")
        
        flash('Registration successful! Please login.')
        return redirect(url_for('login'))
    return render_template('register_doctor.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('index'))

@app.route('/patient/dashboard')
@login_required
def patient_dashboard():
    if current_user.user_type != 'patient':
        return redirect(url_for('index'))
    predictions = Prediction.query.filter_by(user_id=current_user.id).order_by(Prediction.timestamp.desc()).all()
    return render_template('patient_dashboard.html', predictions=predictions)

@app.route('/doctor/dashboard')
@login_required
def doctor_dashboard():
    if current_user.user_type != 'doctor':
        return redirect(url_for('index'))
    
    # Debug: Check if doctor profile exists
    doctor_profile = Doctor.query.filter_by(user_id=current_user.id).first()
    if not doctor_profile:
        flash('Doctor profile not found. Please contact administrator.')
        return redirect(url_for('index'))
    
    # Get all patients with their user info
    patients = db.session.query(Patient, User).join(User, Patient.user_id == User.id).filter(User.user_type == 'patient').all()
    # Get prediction history for patients (Prediction, Patient, User)
    predictions = db.session.query(Prediction, Patient, User).join(User, Prediction.user_id == User.id).join(Patient, Patient.user_id == User.id).order_by(Prediction.timestamp.desc()).all()
    
    # Debug print
    print(f"Found {len(patients)} patients")
    for patient, user in patients:
        print(f"Patient: {patient.first_name} {patient.last_name}, User: {user.username}")
    
    return render_template('doctor_dashboard.html', patients=patients, predictions=predictions)

@app.route('/admin/dashboard')
@login_required
def admin_dashboard():
    if current_user.user_type != 'admin':
        return redirect(url_for('index'))
    
    # Get all patients with their user info
    patients = db.session.query(Patient, User).join(User, Patient.user_id == User.id).filter(User.user_type == 'patient').all()
    
    # Get all doctors with their user info
    doctors = db.session.query(Doctor, User).join(User, Doctor.user_id == User.id).filter(User.user_type == 'doctor').all()
    
    # Debug print
    print(f"Found {len(patients)} patients and {len(doctors)} doctors")
    for patient, user in patients:
        print(f"Patient: {patient.first_name} {patient.last_name}, User: {user.username}")
    for doctor, user in doctors:
        print(f"Doctor: {doctor.first_name} {doctor.last_name}, User: {user.username}")
    
    return render_template('admin_dashboard.html', patients=patients, doctors=doctors)


@app.route('/admin/delete_user/<int:user_id>', methods=['POST'])
@login_required
def delete_user(user_id):
    if current_user.user_type != 'admin':
        return redirect(url_for('index'))

    user = User.query.get(user_id)
    if not user:
        flash('User not found')
        return redirect(url_for('admin_dashboard'))

    # Delete associated profiles and data
    try:
        # Delete predictions
        Prediction.query.filter_by(user_id=user.id).delete()
        # Delete messages where user is sender or receiver
        Message.query.filter((Message.sender_id == user.id) | (Message.receiver_id == user.id)).delete()
        # Delete patient/doctor profile
        Patient.query.filter_by(user_id=user.id).delete()
        Doctor.query.filter_by(user_id=user.id).delete()
        # Finally delete user
        db.session.delete(user)
        db.session.commit()
        flash('User deleted successfully')
    except Exception as e:
        db.session.rollback()
        flash('Error deleting user: ' + str(e))

    return redirect(url_for('admin_dashboard'))

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    if current_user.user_type != 'patient':
        return redirect(url_for('index'))
    
    if 'file' not in request.files:
        return 'No file uploaded'
    file = request.files['file']
    if file.filename == '':
        return 'No file selected'
    if file:
        image = Image.open(io.BytesIO(file.read())).convert('RGB')
        image_tensor = transform(image).unsqueeze(0)
        with torch.no_grad():
            output = model(image_tensor)
            probabilities = torch.softmax(output, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            prediction = classes[predicted.item()]
            confidence_score = confidence.item() * 100
        
        # Save prediction to database
        image_filename = f"prediction_{current_user.id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        image_path = os.path.join('static', 'uploads', image_filename)
        os.makedirs(os.path.dirname(image_path), exist_ok=True)
        image.save(image_path)
        
        prediction_record = Prediction(
            user_id=current_user.id,
            image_path=image_path,
            prediction=prediction,
            confidence=confidence_score
        )
        db.session.add(prediction_record)
        db.session.commit()
        
        return render_template('result.html', prediction=prediction, confidence=confidence_score)

@app.route('/disease_info')
@login_required
def disease_info():
    return render_template('disease_info.html')

@app.route('/send_message', methods=['POST'])
@login_required
def send_message():
    if current_user.user_type != 'doctor':
        return redirect(url_for('index'))
    
    receiver_id = request.form['receiver_id']
    content = request.form['content']
    
    message = Message(sender_id=current_user.id, receiver_id=receiver_id, content=content)
    db.session.add(message)
    db.session.commit()
    
    flash('Message sent successfully!')
    return redirect(url_for('doctor_dashboard'))

@app.route('/chat', methods=['POST'])
@login_required
def chat():
    if current_user.user_type != 'patient':
        return jsonify({'error': 'Unauthorized'}), 403
    
    user_message = request.json.get('message')
    if not user_message:
        return jsonify({'error': 'No message provided'}), 400
    
    try:
        response = gemini_model.generate_content(user_message)
        bot_reply = response.text
        return jsonify({'reply': bot_reply})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/messages')
@login_required
def messages():
    if current_user.user_type != 'patient':
        return redirect(url_for('index'))
    
    received_messages = Message.query.filter_by(receiver_id=current_user.id).order_by(Message.timestamp.desc()).all()
    return render_template('messages.html', messages=received_messages)

if __name__ == '__main__':
    with app.app_context():
        # Only create tables if they don't exist (don't drop existing data)
        db.create_all()
        
        # Check if admin exists, create if not
        admin = User.query.filter_by(username='admin').first()
        if not admin:
            admin = User(username='admin', email='admin@eyedisease.com', 
                       password='admin123', user_type='admin')
            db.session.add(admin)
            db.session.commit()
            print("Created admin account")
        
        # Check if default doctor exists, create if not
        doctor_user = User.query.filter_by(username='doctor').first()
        if not doctor_user:
            doctor_user = User(username='doctor', email='doctor@eyedisease.com', 
                             password='doctor123', user_type='doctor')
            db.session.add(doctor_user)
            db.session.commit()
            
            doctor_profile = Doctor(
                user_id=doctor_user.id,
                first_name='John',
                last_name='Smith',
                specialization='Ophthalmology',
                license_number='DOC123456',
                phone='123-456-7890'
            )
            db.session.add(doctor_profile)
            db.session.commit()
            print("Created default doctor account")
        
        print("Database initialized successfully")
        print("Admin: admin/admin123")
        print("Doctor: doctor/doctor123")
    
    app.run(debug=True)
