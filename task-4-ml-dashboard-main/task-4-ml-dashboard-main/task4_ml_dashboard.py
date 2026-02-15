# task4_ml_dashboard.py
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from tkinter import font as tkfont
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, confusion_matrix, classification_report,
                           roc_curve, auc, precision_recall_curve)
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import json
import datetime
import os
import warnings
warnings.filterwarnings('ignore')

class MLDashboard:
    def __init__(self, root):
        self.root = root
        self.root.title("🤖 ML Model Dashboard - Task 4")
        self.root.geometry("1600x900")
        self.root.configure(bg='#1a1a2e')
        
        # Data storage
        self.data = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.results = {}
        self.vectorizer = None
        self.scaler = None
        
        # Color scheme
        self.colors = {
            'bg_dark': '#1a1a2e',
            'bg_light': '#16213e',
            'card': '#0f3460',
            'accent': '#e94560',
            'secondary': '#00b4d8',
            'success': '#2ecc71',
            'warning': '#f39c12',
            'danger': '#e74c3c',
            'text_light': '#ffffff',
            'text_dark': '#bdc3c7'
        }
        
        # Current dataset info
        self.dataset_info = {
            'name': 'None',
            'rows': 0,
            'columns': 0,
            'target': 'None',
            'type': 'None'
        }
        
        # Create GUI
        self.setup_gui()
        
        # Load sample dataset
        self.load_sample_dataset()
    
    def setup_gui(self):
        # Create custom fonts
        title_font = tkfont.Font(family="Helvetica", size=24, weight="bold")
        heading_font = tkfont.Font(family="Helvetica", size=16, weight="bold")
        normal_font = tkfont.Font(family="Helvetica", size=11)
        mono_font = tkfont.Font(family="Consolas", size=10)
        
        # Header Frame
        header_frame = tk.Frame(self.root, bg=self.colors['accent'], height=120)
        header_frame.pack(fill=tk.X)
        header_frame.pack_propagate(False)
        
        # Title
        title_label = tk.Label(header_frame,
                              text="🤖 MACHINE LEARNING DASHBOARD",
                              font=title_font,
                              bg=self.colors['accent'],
                              fg='white',
                              pady=30)
        title_label.pack(side=tk.LEFT, padx=40)
        
        # Status indicator
        self.status_var = tk.StringVar(value="● Ready")
        status_label = tk.Label(header_frame,
                               textvariable=self.status_var,
                               font=normal_font,
                               bg=self.colors['accent'],
                               fg='#00ff00')
        status_label.pack(side=tk.RIGHT, padx=40)
        
        # Main container
        main_container = tk.Frame(self.root, bg=self.colors['bg_dark'])
        main_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Left Panel - Controls
        left_panel = tk.Frame(main_container, bg=self.colors['card'], width=350)
        left_panel.pack(side=tk.LEFT, fill=tk.Y)
        left_panel.pack_propagate(False)
        
        # Dataset Section
        dataset_frame = tk.LabelFrame(left_panel,
                                     text="📁 DATASET",
                                     font=heading_font,
                                     bg=self.colors['card'],
                                     fg=self.colors['text_light'],
                                     padx=15,
                                     pady=15)
        dataset_frame.pack(fill=tk.X, padx=10, pady=10)
        
        # Dataset info display
        self.dataset_text = tk.Text(dataset_frame,
                                   height=8,
                                   font=mono_font,
                                   bg=self.colors['bg_light'],
                                   fg=self.colors['text_light'],
                                   wrap=tk.WORD,
                                   relief=tk.FLAT)
        self.dataset_text.pack(fill=tk.X)
        self.dataset_text.insert(1.0, "No dataset loaded")
        self.dataset_text.config(state=tk.DISABLED)
        
        # Dataset buttons
        dataset_buttons = [
            ("📊 Load Sample", self.load_sample_dataset, '#3498db'),
            ("📂 Import CSV", self.import_dataset, '#2ecc71'),
            ("👁️ Preview", self.preview_dataset, '#f39c12'),
            ("🔍 Analyze", self.analyze_dataset, '#9b59b6')
        ]
        
        btn_frame = tk.Frame(dataset_frame, bg=self.colors['card'])
        btn_frame.pack(fill=tk.X, pady=(10, 0))
        
        for text, command, color in dataset_buttons:
            btn = tk.Button(btn_frame,
                          text=text,
                          command=command,
                          bg=color,
                          fg='white',
                          font=normal_font,
                          relief=tk.RAISED,
                          padx=10,
                          pady=8)
            btn.pack(side=tk.LEFT, padx=2, fill=tk.X, expand=True)
        
        # ML Configuration Section
        ml_frame = tk.LabelFrame(left_panel,
                                text="⚙️ ML CONFIGURATION",
                                font=heading_font,
                                bg=self.colors['card'],
                                fg=self.colors['text_light'],
                                padx=15,
                                pady=15)
        ml_frame.pack(fill=tk.X, padx=10, pady=10)
        
        # Target variable selection
        target_frame = tk.Frame(ml_frame, bg=self.colors['card'])
        target_frame.pack(fill=tk.X, pady=(0, 10))
        
        tk.Label(target_frame,
                text="Target Variable:",
                bg=self.colors['card'],
                fg=self.colors['text_light']).pack(side=tk.LEFT)
        
        self.target_var = tk.StringVar()
        self.target_combo = ttk.Combobox(target_frame,
                                        textvariable=self.target_var,
                                        state="readonly",
                                        width=20)
        self.target_combo.pack(side=tk.RIGHT)
        
        # Test size slider
        test_frame = tk.Frame(ml_frame, bg=self.colors['card'])
        test_frame.pack(fill=tk.X, pady=(0, 10))
        
        tk.Label(test_frame,
                text=f"Test Size: 30%",
                bg=self.colors['card'],
                fg=self.colors['text_light']).pack()
        
        self.test_size = tk.DoubleVar(value=0.3)
        test_slider = tk.Scale(test_frame,
                              from_=0.1,
                              to=0.5,
                              resolution=0.05,
                              orient=tk.HORIZONTAL,
                              variable=self.test_size,
                              bg=self.colors['card'],
                              fg=self.colors['text_light'],
                              troughcolor=self.colors['bg_light'],
                              command=lambda x: self.update_test_size_label())
        test_slider.pack(fill=tk.X)
        
        # Random state
        random_frame = tk.Frame(ml_frame, bg=self.colors['card'])
        random_frame.pack(fill=tk.X, pady=(0, 10))
        
        tk.Label(random_frame,
                text="Random State:",
                bg=self.colors['card'],
                fg=self.colors['text_light']).pack(side=tk.LEFT)
        
        self.random_state = tk.IntVar(value=42)
        random_spinbox = tk.Spinbox(random_frame,
                                   from_=0,
                                   to=100,
                                   textvariable=self.random_state,
                                   width=10)
        random_spinbox.pack(side=tk.RIGHT)
        
        # Model Selection Section
        model_frame = tk.LabelFrame(left_panel,
                                   text="🎯 SELECT MODELS",
                                   font=heading_font,
                                   bg=self.colors['card'],
                                   fg=self.colors['text_light'],
                                   padx=15,
                                   pady=15)
        model_frame.pack(fill=tk.X, padx=10, pady=10)
        
        # Model checkboxes
        self.model_vars = {
            'Naive Bayes': tk.BooleanVar(value=True),
            'Logistic Regression': tk.BooleanVar(value=True),
            'SVM': tk.BooleanVar(value=True),
            'Random Forest': tk.BooleanVar(value=True),
            'Decision Tree': tk.BooleanVar(value=True),
            'Gradient Boosting': tk.BooleanVar(value=False)
        }
        
        for model_name, var in self.model_vars.items():
            cb = tk.Checkbutton(model_frame,
                              text=model_name,
                              variable=var,
                              bg=self.colors['card'],
                              fg=self.colors['text_light'],
                              selectcolor=self.colors['card'],
                              activebackground=self.colors['card'])
            cb.pack(anchor='w', pady=2)
        
        # Action Buttons Section
        action_frame = tk.LabelFrame(left_panel,
                                    text="🚀 ACTIONS",
                                    font=heading_font,
                                    bg=self.colors['card'],
                                    fg=self.colors['text_light'],
                                    padx=15,
                                    pady=15)
        action_frame.pack(fill=tk.X, padx=10, pady=10)
        
        action_buttons = [
            ("▶️ Train Models", self.train_models, '#2ecc71'),
            ("📊 Evaluate", self.evaluate_models, '#3498db'),
            ("📈 Visualize", self.visualize_results, '#9b59b6'),
            ("💾 Save Model", self.save_best_model, '#f39c12'),
            ("🧹 Reset", self.reset_dashboard, '#e74c3c'),
            ("📤 Export Report", self.export_report, '#00b4d8')
        ]
        
        for text, command, color in action_buttons:
            btn = tk.Button(action_frame,
                          text=text,
                          command=command,
                          bg=color,
                          fg='white',
                          font=normal_font,
                          relief=tk.RAISED,
                          padx=10,
                          pady=12,
                          width=20)
            btn.pack(pady=5)
        
        # Right Panel - Display Area
        right_panel = tk.Frame(main_container, bg=self.colors['bg_dark'])
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # Create Notebook for tabs
        self.notebook = ttk.Notebook(right_panel)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # Style the notebook
        style = ttk.Style()
        style.configure('TNotebook', background=self.colors['bg_dark'])
        style.configure('TNotebook.Tab', background=self.colors['card'], 
                       foreground=self.colors['text_light'])
        
        # Tab 1: Data Preview
        self.tab1 = tk.Frame(self.notebook, bg=self.colors['bg_dark'])
        self.notebook.add(self.tab1, text="📋 Data")
        
        self.data_text = scrolledtext.ScrolledText(self.tab1,
                                                  height=25,
                                                  font=mono_font,
                                                  bg=self.colors['bg_light'],
                                                  fg=self.colors['text_light'])
        self.data_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Tab 2: Training Results
        self.tab2 = tk.Frame(self.notebook, bg=self.colors['bg_dark'])
        self.notebook.add(self.tab2, text="📊 Results")
        
        self.results_text = scrolledtext.ScrolledText(self.tab2,
                                                     height=25,
                                                     font=mono_font,
                                                     bg=self.colors['bg_light'],
                                                     fg=self.colors['text_light'])
        self.results_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Tab 3: Visualizations
        self.tab3 = tk.Frame(self.notebook, bg=self.colors['bg_dark'])
        self.notebook.add(self.tab3, text="📈 Charts")
        
        self.chart_frame = tk.Frame(self.tab3, bg=self.colors['bg_dark'])
        self.chart_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Tab 4: Model Testing
        self.tab4 = tk.Frame(self.notebook, bg=self.colors['bg_dark'])
        self.notebook.add(self.tab4, text="🧪 Test")
        
        # Test input frame
        test_input_frame = tk.Frame(self.tab4, bg=self.colors['bg_dark'], pady=20)
        test_input_frame.pack(fill=tk.X, padx=20)
        
        tk.Label(test_input_frame,
                text="Test Custom Input:",
                font=heading_font,
                bg=self.colors['bg_dark'],
                fg=self.colors['text_light']).pack(anchor='w')
        
        self.test_input = tk.Text(test_input_frame,
                                 height=4,
                                 font=normal_font,
                                 bg=self.colors['bg_light'],
                                 fg=self.colors['text_light'])
        self.test_input.pack(fill=tk.X, pady=10)
        self.test_input.insert(1.0, "Enter text or values to test...")
        
        test_btn_frame = tk.Frame(test_input_frame, bg=self.colors['bg_dark'])
        test_btn_frame.pack(fill=tk.X)
        
        tk.Button(test_btn_frame,
                 text="Predict",
                 command=self.predict_custom_input,
                 bg=self.colors['success'],
                 fg='white',
                 padx=20,
                 pady=10).pack(side=tk.LEFT, padx=5)
        
        tk.Button(test_btn_frame,
                 text="Clear",
                 command=lambda: self.test_input.delete(1.0, tk.END),
                 bg=self.colors['warning'],
                 fg='white',
                 padx=20,
                 pady=10).pack(side=tk.LEFT, padx=5)
        
        # Test results display
        self.test_results = scrolledtext.ScrolledText(self.tab4,
                                                     height=15,
                                                     font=mono_font,
                                                     bg=self.colors['bg_light'],
                                                     fg=self.colors['text_light'])
        self.test_results.pack(fill=tk.BOTH, expand=True, padx=20, pady=(0, 20))
        
        # Status Bar at bottom
        status_bar = tk.Frame(self.root, bg=self.colors['card'], height=30)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        status_bar.pack_propagate(False)
        
        self.progress_var = tk.StringVar(value="Ready")
        progress_label = tk.Label(status_bar,
                                 textvariable=self.progress_var,
                                 bg=self.colors['card'],
                                 fg=self.colors['text_light'])
        progress_label.pack(side=tk.LEFT, padx=20)
        
        # Progress bar
        self.progress = ttk.Progressbar(status_bar,
                                       orient=tk.HORIZONTAL,
                                       length=200,
                                       mode='determinate')
        self.progress.pack(side=tk.RIGHT, padx=20)
    
    def update_status(self, message, progress=0):
        """Update status bar"""
        self.progress_var.set(message)
        self.progress['value'] = progress
        self.root.update()
    
    def update_test_size_label(self):
        """Update test size label"""
        for widget in self.root.winfo_children():
            if isinstance(widget, tk.Frame):
                for child in widget.winfo_children():
                    if isinstance(child, tk.Frame):
                        for grandchild in child.winfo_children():
                            if isinstance(grandchild, tk.Label) and "Test Size:" in grandchild.cget("text"):
                                grandchild.config(text=f"Test Size: {int(self.test_size.get()*100)}%")
    
    def create_sample_dataset(self):
        """Create a sample spam dataset"""
        np.random.seed(42)
        
        # Spam messages
        spam_messages = [
            "WINNER!! You have won a $1000 gift card! Claim now!",
            "Congratulations! You've been selected for a free iPhone!",
            "URGENT: Your account needs verification. Click here!",
            "Earn $5000 per week from home! No experience needed.",
            "Limited time offer! 50% discount on all products!",
            "Your account has been compromised. Verify immediately.",
            "Get rich quick! Invest now and double your money.",
            "FREE prescription drugs! Order online today.",
            "You have unclaimed money waiting. Click to claim.",
            "Make $1000 daily with this simple trick!",
            "Exclusive offer just for you! Don't miss out!",
            "Your lottery ticket has won! Claim your prize!",
            "Bank alert: Unusual activity detected.",
            "You qualify for a special loan offer!",
            "Secret to weight loss revealed! Click now!",
            "Your package delivery failed. Reschedule here.",
            "Tax refund available! Claim immediately.",
            "Job offer with high salary! Apply now!",
            "Your subscription is about to expire. Renew now!",
            "Security alert: Login from new device."
        ]
        
        # Ham messages
        ham_messages = [
            "Hey, are we meeting for lunch tomorrow?",
            "Please find the attached document for review.",
            "Meeting scheduled for 3 PM in conference room.",
            "Can you send me the report by EOD?",
            "Thanks for your help with the project.",
            "Don't forget to buy milk on your way home.",
            "The presentation went well today.",
            "Let's catch up over coffee this weekend.",
            "I'll be working from home tomorrow.",
            "The project deadline has been extended.",
            "Can you review my code when you get time?",
            "Let's discuss the internship project tomorrow.",
            "The weather is nice today, isn't it?",
            "I enjoyed the movie we watched yesterday.",
            "What time is our team meeting tomorrow?",
            "Please submit your timesheet by Friday.",
            "I'll be late for the morning meeting.",
            "Happy birthday! Have a great day!",
            "Let me know if you need any help.",
            "Looking forward to our collaboration."
        ]
        
        # Create DataFrame
        data = {
            'message': spam_messages + ham_messages,
            'label': ['spam'] * len(spam_messages) + ['ham'] * len(ham_messages),
            'length': [len(msg) for msg in spam_messages + ham_messages],
            'has_currency': [1 if any(c in msg for c in ['$', '€', '£']) else 0 for msg in spam_messages + ham_messages],
            'has_urgent': [1 if any(word in msg.lower() for word in ['urgent', 'immediately', 'now']) else 0 for msg in spam_messages + ham_messages],
            'has_exclamation': [1 if '!' in msg else 0 for msg in spam_messages + ham_messages]
        }
        
        df = pd.DataFrame(data)
        return df
    
    def load_sample_dataset(self):
        """Load sample dataset"""
        self.update_status("Loading sample dataset...", 20)
        
        try:
            self.data = self.create_sample_dataset()
            self.dataset_info = {
                'name': 'Spam/Ham Dataset',
                'rows': len(self.data),
                'columns': len(self.data.columns),
                'target': 'label',
                'type': 'Text Classification'
            }
            
            # Update target combo
            self.target_combo['values'] = list(self.data.columns)
            self.target_var.set('label')
            
            # Update dataset info display
            self.update_dataset_display()
            
            self.preview_dataset()
            self.update_status("Sample dataset loaded successfully!", 100)
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load sample dataset:\n{str(e)}")
            self.update_status("Error loading dataset", 0)
    
    def import_dataset(self):
        """Import dataset from CSV file"""
        file_path = filedialog.askopenfilename(
            title="Select CSV File",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        
        if file_path:
            try:
                self.update_status(f"Importing {os.path.basename(file_path)}...", 30)
                self.data = pd.read_csv(file_path)
                
                # Update dataset info
                self.dataset_info = {
                    'name': os.path.basename(file_path),
                    'rows': len(self.data),
                    'columns': len(self.data.columns),
                    'target': 'Select...',
                    'type': 'Custom Dataset'
                }
                
                # Update target combo
                self.target_combo['values'] = list(self.data.columns)
                self.target_var.set('Select...')
                
                # Update display
                self.update_dataset_display()
                self.preview_dataset()
                
                self.update_status(f"Dataset imported: {len(self.data)} rows", 100)
                messagebox.showinfo("Success", f"Successfully imported {len(self.data)} records")
                
            except Exception as e:
                messagebox.showerror("Import Error", f"Failed to import file:\n{str(e)}")
                self.update_status("Import failed", 0)
    
    def update_dataset_display(self):
        """Update dataset information display"""
        self.dataset_text.config(state=tk.NORMAL)
        self.dataset_text.delete(1.0, tk.END)
        
        info_text = f"""
{'='*50}
DATASET INFORMATION
{'='*50}

📊 Name: {self.dataset_info['name']}
📈 Type: {self.dataset_info['type']}
📁 Rows: {self.dataset_info['rows']:,}
🗂️ Columns: {self.dataset_info['columns']}
🎯 Target: {self.dataset_info['target']}

{'='*50}
COLUMNS:
{'='*50}
"""
        for i, col in enumerate(self.data.columns, 1):
            info_text += f"{i}. {col}\n"
        
        info_text += f"\n{'='*50}"
        
        self.dataset_text.insert(1.0, info_text)
        self.dataset_text.config(state=tk.DISABLED)
    
    def preview_dataset(self):
        """Preview the dataset"""
        if self.data is None:
            messagebox.showwarning("No Data", "Please load a dataset first!")
            return
        
        self.notebook.select(0)  # Switch to data tab
        
        preview_text = f"""
{'='*80}
DATASET PREVIEW: {self.dataset_info['name']}
{'='*80}

📊 SHAPE: {self.data.shape[0]} rows × {self.data.shape[1]} columns

{'='*80}
FIRST 10 ROWS:
{'='*80}
{self.data.head(10).to_string()}

{'='*80}
DATA TYPES:
{'='*80}
{self.data.dtypes.to_string()}

{'='*80}
MISSING VALUES:
{'='*80}
{self.data.isnull().sum().to_string()}

{'='*80}
BASIC STATISTICS:
{'='*80}
{self.data.describe(include='all').to_string()}
"""
        
        self.data_text.delete(1.0, tk.END)
        self.data_text.insert(1.0, preview_text)
        self.update_status("Dataset preview updated", 0)
    
    def analyze_dataset(self):
        """Perform dataset analysis"""
        if self.data is None:
            messagebox.showwarning("No Data", "Please load a dataset first!")
            return
        
        self.update_status("Analyzing dataset...", 40)
        
        try:
            analysis_text = f"""
{'='*80}
DATASET ANALYSIS REPORT
{'='*80}

📊 DATASET OVERVIEW:
{'='*40}
• Total Samples: {len(self.data):,}
• Features: {len(self.data.columns)}
• Memory Usage: {self.data.memory_usage(deep=True).sum() / 1024:.2f} KB

{'='*80}
📈 FEATURE ANALYSIS:
{'='*40}"""
            
            for col in self.data.columns:
                dtype = self.data[col].dtype
                unique = self.data[col].nunique()
                nulls = self.data[col].isnull().sum()
                
                analysis_text += f"\n\n📌 {col}:"
                analysis_text += f"\n   Type: {dtype}"
                analysis_text += f"\n   Unique Values: {unique}"
                analysis_text += f"\n   Missing Values: {nulls} ({nulls/len(self.data)*100:.1f}%)"
                
                if dtype in ['int64', 'float64']:
                    analysis_text += f"\n   Min: {self.data[col].min():.2f}"
                    analysis_text += f"\n   Max: {self.data[col].max():.2f}"
                    analysis_text += f"\n   Mean: {self.data[col].mean():.2f}"
                    analysis_text += f"\n   Std: {self.data[col].std():.2f}"
            
            # Target variable analysis (if selected)
            target = self.target_var.get()
            if target != 'Select...' and target in self.data.columns:
                analysis_text += f"""
{'='*80}
🎯 TARGET VARIABLE ANALYSIS: {target}
{'='*40}
• Type: {self.data[target].dtype}
• Unique Classes: {self.data[target].nunique()}
• Class Distribution:"""
                
                class_dist = self.data[target].value_counts()
                for class_name, count in class_dist.items():
                    percentage = (count / len(self.data)) * 100
                    analysis_text += f"\n   - {class_name}: {count} ({percentage:.1f}%)"
                
                # Check for class imbalance
                if len(class_dist) > 0:
                    max_count = class_dist.max()
                    min_count = class_dist.min()
                    imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
                    
                    analysis_text += f"\n\n• Imbalance Ratio: {imbalance_ratio:.2f}"
                    if imbalance_ratio > 5:
                        analysis_text += "\n   ⚠️ Warning: Significant class imbalance detected!"
            
            self.data_text.delete(1.0, tk.END)
            self.data_text.insert(1.0, analysis_text)
            self.update_status("Dataset analysis completed!", 100)
            
        except Exception as e:
            messagebox.showerror("Analysis Error", f"Failed to analyze dataset:\n{str(e)}")
            self.update_status("Analysis failed", 0)
    
    def preprocess_data(self):
        """Preprocess the data for ML"""
        if self.data is None:
            return False
        
        target = self.target_var.get()
        if target == 'Select...' or target not in self.data.columns:
            messagebox.showwarning("Target Error", "Please select a target variable!")
            return False
        
        try:
            # Separate features and target
            X = self.data.drop(columns=[target])
            y = self.data[target]
            
            # Handle text features
            text_columns = X.select_dtypes(include=['object']).columns
            
            if len(text_columns) > 0:
                # Use TF-IDF for text features
                self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
                text_features = self.vectorizer.fit_transform(X[text_columns[0]].fillna(''))
                
                # Combine with numeric features
                numeric_features = X.select_dtypes(include=['int64', 'float64']).values
                if numeric_features.shape[1] > 0:
                    self.scaler = StandardScaler()
                    numeric_features = self.scaler.fit_transform(numeric_features)
                    X_processed = np.hstack([text_features.toarray(), numeric_features])
                else:
                    X_processed = text_features.toarray()
            else:
                # Only numeric features
                self.scaler = StandardScaler()
                X_processed = self.scaler.fit_transform(X.values)
            
            # Encode target variable if categorical
            if y.dtype == 'object':
                self.le = LabelEncoder()
                y_processed = self.le.fit_transform(y)
            else:
                y_processed = y.values
                self.le = None
            
            # Split data
            test_size = self.test_size.get()
            random_state = self.random_state.get()
            
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                X_processed, y_processed, test_size=test_size, random_state=random_state, stratify=y_processed
            )
            
            return True
            
        except Exception as e:
            messagebox.showerror("Preprocessing Error", f"Failed to preprocess data:\n{str(e)}")
            return False
    
    def train_models(self):
        """Train selected ML models"""
        if not self.preprocess_data():
            return
        
        # Get selected models
        selected_models = [name for name, var in self.model_vars.items() if var.get()]
        
        if not selected_models:
            messagebox.showwarning("No Models", "Please select at least one model to train!")
            return
        
        self.update_status("Training models...", 50)
        self.models = {}
        self.results = {}
        
        try:
            # Define models
            model_configs = {
                'Naive Bayes': MultinomialNB(),
                'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
                'SVM': SVC(kernel='linear', probability=True, random_state=42),
                'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
                'Decision Tree': DecisionTreeClassifier(random_state=42),
                'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
            }
            
            results_text = f"""
{'='*80}
MACHINE LEARNING MODEL TRAINING
{'='*80}

📊 Dataset: {self.dataset_info['name']}
🎯 Target: {self.target_var.get()}
📈 Train/Test Split: {int((1-self.test_size.get())*100)}%/{int(self.test_size.get()*100)}%
🔢 Random State: {self.random_state.get()}
🤖 Selected Models: {', '.join(selected_models)}

{'='*80}
TRAINING PROGRESS:
{'='*80}
"""
            
            self.results_text.delete(1.0, tk.END)
            self.results_text.insert(1.0, results_text)
            self.notebook.select(1)  # Switch to results tab
            
            # Train each selected model
            for i, model_name in enumerate(selected_models):
                self.update_status(f"Training {model_name}...", 50 + (i * 10))
                
                model = model_configs[model_name]
                model.fit(self.X_train, self.y_train)
                
                # Make predictions
                y_pred = model.predict(self.X_test)
                y_prob = model.predict_proba(self.X_test) if hasattr(model, "predict_proba") else None
                
                # Calculate metrics
                accuracy = accuracy_score(self.y_test, y_pred)
                precision = precision_score(self.y_test, y_pred, average='weighted', zero_division=0)
                recall = recall_score(self.y_test, y_pred, average='weighted', zero_division=0)
                f1 = f1_score(self.y_test, y_pred, average='weighted', zero_division=0)
                
                # Store results
                self.models[model_name] = model
                self.results[model_name] = {
                    'model': model,
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1': f1,
                    'predictions': y_pred,
                    'probabilities': y_prob,
                    'confusion_matrix': confusion_matrix(self.y_test, y_pred)
                }
                
                # Update results display
                result_update = f"""
✅ {model_name} Trained Successfully!
   • Accuracy: {accuracy:.4f}
   • Precision: {precision:.4f}
   • Recall: {recall:.4f}
   • F1-Score: {f1:.4f}
{'='*40}
"""
                self.results_text.insert(tk.END, result_update)
                self.results_text.see(tk.END)
                self.root.update()
            
            # Show best model
            if self.results:
                best_model = max(self.results.items(), key=lambda x: x[1]['accuracy'])
                best_update = f"""
{'='*80}
🏆 BEST PERFORMING MODEL
{'='*80}
✨ {best_model[0]}
📊 Accuracy: {best_model[1]['accuracy']:.4f}
⭐ Precision: {best_model[1]['precision']:.4f}
⭐ Recall: {best_model[1]['recall']:.4f}
⭐ F1-Score: {best_model[1]['f1']:.4f}

Ready for evaluation and visualization!
{'='*80}
"""
                self.results_text.insert(tk.END, best_update)
                self.results_text.see(tk.END)
            
            self.update_status("All models trained successfully!", 100)
            
        except Exception as e:
            messagebox.showerror("Training Error", f"Failed to train models:\n{str(e)}")
            self.update_status("Training failed", 0)
    
    def evaluate_models(self):
        """Evaluate trained models"""
        if not self.results:
            messagebox.showwarning("No Models", "Please train models first!")
            return
        
        self.update_status("Evaluating models...", 70)
        
        try:
            evaluation_text = f"""
{'='*80}
MODEL EVALUATION REPORT
{'='*80}

📊 Performance Comparison (Sorted by Accuracy):
{'='*80}
"""
            
            # Sort models by accuracy
            sorted_results = sorted(self.results.items(), key=lambda x: x[1]['accuracy'], reverse=True)
            
            for model_name, results in sorted_results:
                evaluation_text += f"""
🤖 {model_name}:
   Accuracy:    {results['accuracy']:.4f}
   Precision:   {results['precision']:.4f}
   Recall:      {results['recall']:.4f}
   F1-Score:    {results['f1']:.4f}
   {'─' * 40}"""
            
            # Add confusion matrix for best model
            best_model_name, best_results = sorted_results[0]
            evaluation_text += f"""

{'='*80}
📋 CONFUSION MATRIX - {best_model_name}
{'='*80}
{best_results['confusion_matrix']}

{'='*80}
📝 CLASSIFICATION REPORT - {best_model_name}
{'='*80}
{classification_report(self.y_test, best_results['predictions'])}
"""
            
            self.results_text.delete(1.0, tk.END)
            self.results_text.insert(1.0, evaluation_text)
            self.update_status("Model evaluation completed!", 100)
            
        except Exception as e:
            messagebox.showerror("Evaluation Error", f"Failed to evaluate models:\n{str(e)}")
            self.update_status("Evaluation failed", 0)
    
    def visualize_results(self):
        """Create visualization charts"""
        if not self.results:
            messagebox.showwarning("No Results", "Please train and evaluate models first!")
            return
        
        self.update_status("Creating visualizations...", 80)
        
        try:
            # Clear previous charts
            for widget in self.chart_frame.winfo_children():
                widget.destroy()
            
            # Create figure with subplots
            fig = Figure(figsize=(14, 10), dpi=100)
            fig.patch.set_facecolor(self.colors['bg_dark'])
            
            # Plot 1: Model Comparison
            ax1 = fig.add_subplot(221)
            models = list(self.results.keys())
            accuracies = [self.results[m]['accuracy'] for m in models]
            
            bars = ax1.barh(models, accuracies, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFD166', '#06D6A0', '#118AB2'][:len(models)])
            ax1.set_title('Model Accuracy Comparison', fontweight='bold', color='white')
            ax1.set_xlabel('Accuracy', color='white')
            ax1.set_xlim(0, 1)
            ax1.tick_params(colors='white')
            ax1.set_facecolor(self.colors['bg_light'])
            
            for bar, acc in zip(bars, accuracies):
                ax1.text(acc + 0.01, bar.get_y() + bar.get_height()/2,
                        f'{acc:.3f}', va='center', color='white', fontweight='bold')
            
            # Plot 2: Metrics Comparison
            ax2 = fig.add_subplot(222)
            metrics_data = {
                'Accuracy': [self.results[m]['accuracy'] for m in models],
                'Precision': [self.results[m]['precision'] for m in models],
                'Recall': [self.results[m]['recall'] for m in models],
                'F1-Score': [self.results[m]['f1'] for m in models]
            }
            
            x = np.arange(len(models))
            width = 0.2
            
            for i, (metric, values) in enumerate(metrics_data.items()):
                offset = width * i
                ax2.bar(x + offset, values, width, label=metric)
            
            ax2.set_title('Performance Metrics Comparison', fontweight='bold', color='white')
            ax2.set_xlabel('Models', color='white')
            ax2.set_ylabel('Score', color='white')
            ax2.set_xticks(x + width * 1.5)
            ax2.set_xticklabels(models, rotation=45, ha='right', color='white')
            ax2.legend(facecolor=self.colors['bg_light'], edgecolor='white', labelcolor='white')
            ax2.set_facecolor(self.colors['bg_light'])
            ax2.tick_params(colors='white')
            
            # Plot 3: Confusion Matrix Heatmap
            ax3 = fig.add_subplot(223)
            best_model_name = max(self.results.items(), key=lambda x: x[1]['accuracy'])[0]
            cm = self.results[best_model_name]['confusion_matrix']
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax3,
                       cbar_kws={'label': 'Count'})
            ax3.set_title(f'Confusion Matrix - {best_model_name}', fontweight='bold', color='white')
            ax3.set_xlabel('Predicted', color='white')
            ax3.set_ylabel('Actual', color='white')
            ax3.set_facecolor(self.colors['bg_light'])
            
            # Plot 4: ROC Curve (if probabilities available)
            ax4 = fig.add_subplot(224)
            for model_name, results in self.results.items():
                if results['probabilities'] is not None:
                    fpr, tpr, _ = roc_curve(self.y_test, results['probabilities'][:, 1])
                    roc_auc = auc(fpr, tpr)
                    ax4.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc:.3f})')
            
            ax4.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')
            ax4.set_title('ROC Curves', fontweight='bold', color='white')
            ax4.set_xlabel('False Positive Rate', color='white')
            ax4.set_ylabel('True Positive Rate', color='white')
            ax4.legend(facecolor=self.colors['bg_light'], edgecolor='white', labelcolor='white')
            ax4.grid(True, alpha=0.3)
            ax4.set_facecolor(self.colors['bg_light'])
            ax4.tick_params(colors='white')
            
            plt.tight_layout()
            
            # Embed in Tkinter
            canvas = FigureCanvasTkAgg(fig, self.chart_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            
            # Add toolbar
            toolbar = NavigationToolbar2Tk(canvas, self.chart_frame)
            toolbar.update()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            
            self.notebook.select(2)  # Switch to charts tab
            self.update_status("Visualizations created successfully!", 100)
            
        except Exception as e:
            messagebox.showerror("Visualization Error", f"Failed to create visualizations:\n{str(e)}")
            self.update_status("Visualization failed", 0)
    
    def predict_custom_input(self):
        """Predict using custom input"""
        if not self.models:
            messagebox.showwarning("No Models", "Please train models first!")
            return
        
        input_text = self.test_input.get(1.0, tk.END).strip()
        
        if not input_text or input_text == "Enter text or values to test...":
            messagebox.showwarning("No Input", "Please enter text to test!")
            return
        
        try:
            self.update_status("Making predictions...", 90)
            
            predictions = {}
            
            # Preprocess input
            if self.vectorizer is not None:
                # Text input
                text_features = self.vectorizer.transform([input_text])
                
                if self.scaler is not None:
                    # If there are numeric features, we need to handle them
                    # For simplicity, assume only text for now
                    processed_input = text_features.toarray()
                else:
                    processed_input = text_features.toarray()
            else:
                # Numeric input (comma-separated values)
                try:
                    numeric_values = [float(x.strip()) for x in input_text.split(',')]
                    processed_input = self.scaler.transform([numeric_values])
                except:
                    messagebox.showerror("Input Error", "Please enter valid numeric values separated by commas!")
                    return
            
            # Make predictions with all models
            for model_name, model in self.models.items():
                prediction = model.predict(processed_input)[0]
                
                if self.le is not None:
                    prediction_label = self.le.inverse_transform([prediction])[0]
                else:
                    prediction_label = str(prediction)
                
                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(processed_input)[0]
                    prob_text = ", ".join([f"{p:.3f}" for p in probabilities])
                else:
                    prob_text = "N/A"
                
                predictions[model_name] = {
                    'label': prediction_label,
                    'probabilities': prob_text
                }
            
            # Display results
            results_text = f"""
{'='*80}
PREDICTION RESULTS
{'='*80}

📝 Input: {input_text}

{'='*80}
🤖 MODEL PREDICTIONS:
{'='*80}
"""
            
            for model_name, pred in predictions.items():
                results_text += f"""
🎯 {model_name}:
   • Prediction: {pred['label']}
   • Probabilities: [{pred['probabilities']}]
{'─' * 40}"""
            
            # Add confidence analysis
            results_text += f"""
{'='*80}
📊 CONFIDENCE ANALYSIS:
{'='*80}
"""
            
            # Find consensus
            all_predictions = [pred['label'] for pred in predictions.values()]
            unique_predictions = set(all_predictions)
            
            if len(unique_predictions) == 1:
                results_text += f"✅ All models agree: {list(unique_predictions)[0]}"
            else:
                results_text += f"⚠️ Models disagree: {', '.join(unique_predictions)}"
                results_text += f"\n\nMost common prediction: {max(set(all_predictions), key=all_predictions.count)}"
            
            self.test_results.delete(1.0, tk.END)
            self.test_results.insert(1.0, results_text)
            self.notebook.select(3)  # Switch to test tab
            
            self.update_status("Predictions completed!", 100)
            
        except Exception as e:
            messagebox.showerror("Prediction Error", f"Failed to make prediction:\n{str(e)}")
            self.update_status("Prediction failed", 0)
    
    def save_best_model(self):
        """Save the best performing model"""
        if not self.results:
            messagebox.showwarning("No Models", "Please train models first!")
            return
        
        try:
            # Get best model
            best_model_name = max(self.results.items(), key=lambda x: x[1]['accuracy'])[0]
            best_model = self.models[best_model_name]
            
            # Create filename with timestamp
            timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"best_model_{best_model_name.lower().replace(' ', '_')}_{timestamp}.pkl"
            
            # Save model
            joblib.dump(best_model, filename)
            
            # Save preprocessing objects if they exist
            if self.vectorizer is not None:
                joblib.dump(self.vectorizer, f'vectorizer_{timestamp}.pkl')
            
            if self.scaler is not None:
                joblib.dump(self.scaler, f'scaler_{timestamp}.pkl')
            
            if self.le is not None:
                joblib.dump(self.le, f'label_encoder_{timestamp}.pkl')
            
            # Save model info
            model_info = {
                'model_name': best_model_name,
                'accuracy': self.results[best_model_name]['accuracy'],
                'dataset': self.dataset_info['name'],
                'target': self.target_var.get(),
                'timestamp': timestamp,
                'features': list(self.data.columns) if self.data is not None else []
            }
            
            with open(f'model_info_{timestamp}.json', 'w') as f:
                json.dump(model_info, f, indent=4)
            
            messagebox.showinfo("Model Saved", 
                              f"Best model ({best_model_name}) saved successfully!\n\n"
                              f"Files saved:\n"
                              f"1. {filename}\n"
                              f"2. model_info_{timestamp}.json\n"
                              f"3. Preprocessing objects (if applicable)")
            
            self.update_status(f"Model saved: {filename}", 100)
            
        except Exception as e:
            messagebox.showerror("Save Error", f"Failed to save model:\n{str(e)}")
            self.update_status("Save failed", 0)
    
    def export_report(self):
        """Export comprehensive report"""
        if not self.results:
            messagebox.showwarning("No Results", "Please train models first!")
            return
        
        try:
            timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            
            # Create report directory
            report_dir = f"ml_report_{timestamp}"
            os.makedirs(report_dir, exist_ok=True)
            
            # Save dataset info
            dataset_info = {
                'name': self.dataset_info['name'],
                'rows': self.dataset_info['rows'],
                'columns': self.dataset_info['columns'],
                'target': self.target_var.get(),
                'type': self.dataset_info['type']
            }
            
            with open(f"{report_dir}/dataset_info.json", 'w') as f:
                json.dump(dataset_info, f, indent=4)
            
            # Save model results
            results_data = {}
            for model_name, results in self.results.items():
                results_data[model_name] = {
                    'accuracy': float(results['accuracy']),
                    'precision': float(results['precision']),
                    'recall': float(results['recall']),
                    'f1_score': float(results['f1'])
                }
            
            with open(f"{report_dir}/model_results.json", 'w') as f:
                json.dump(results_data, f, indent=4)
            
            # Save best model
            best_model_name = max(self.results.items(), key=lambda x: x[1]['accuracy'])[0]
            joblib.dump(self.models[best_model_name], f"{report_dir}/best_model.pkl")
            
            # Create text report
            report_text = f"""
{'='*80}
MACHINE LEARNING PROJECT REPORT
{'='*80}

Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

{'='*80}
1. DATASET INFORMATION
{'='*80}
• Name: {self.dataset_info['name']}
• Type: {self.dataset_info['type']}
• Samples: {self.dataset_info['rows']:,}
• Features: {self.dataset_info['columns']}
• Target Variable: {self.target_var.get()}

{'='*80}
2. MODEL PERFORMANCE RESULTS
{'='*80}
"""
            
            # Add model results
            sorted_results = sorted(self.results.items(), key=lambda x: x[1]['accuracy'], reverse=True)
            for i, (model_name, results) in enumerate(sorted_results, 1):
                report_text += f"""
{i}. {model_name}
   • Accuracy:  {results['accuracy']:.4f}
   • Precision: {results['precision']:.4f}
   • Recall:    {results['recall']:.4f}
   • F1-Score:  {results['f1']:.4f}
"""
            
            # Add best model info
            report_text += f"""
{'='*80}
3. BEST MODEL
{'='*80}
• Name: {best_model_name}
• Accuracy: {self.results[best_model_name]['accuracy']:.4f}
• Saved as: best_model.pkl

{'='*80}
4. CONFIGURATION
{'='*80}
• Test Size: {int(self.test_size.get()*100)}%
• Random State: {self.random_state.get()}
• Models Trained: {len(self.results)}

{'='*80}
5. RECOMMENDATIONS
{'='*80}
• Best performing model: {best_model_name}
• Consider hyperparameter tuning for further improvement
• Evaluate on additional metrics if needed
• Test with different random states for stability
"""
            
            # Save text report
            with open(f"{report_dir}/report.txt", 'w', encoding='utf-8') as f:
                f.write(report_text)
            
            # Save visualizations
            if hasattr(self, 'chart_frame'):
                for widget in self.chart_frame.winfo_children():
                    if isinstance(widget, FigureCanvasTkAgg):
                        fig = widget.figure
                        fig.savefig(f"{report_dir}/visualizations.png", dpi=150, bbox_inches='tight')
                        break
            
            messagebox.showinfo("Report Exported",
                              f"Comprehensive report exported successfully!\n\n"
                              f"Location: {os.path.abspath(report_dir)}\n"
                              f"Files created:\n"
                              f"1. dataset_info.json\n"
                              f"2. model_results.json\n"
                              f"3. best_model.pkl\n"
                              f"4. report.txt\n"
                              f"5. visualizations.png (if available)")
            
            self.update_status(f"Report exported to {report_dir}", 100)
            
        except Exception as e:
            messagebox.showerror("Export Error", f"Failed to export report:\n{str(e)}")
            self.update_status("Export failed", 0)
    
    def reset_dashboard(self):
        """Reset the dashboard to initial state"""
        if messagebox.askyesno("Reset Dashboard", "Are you sure you want to reset the dashboard? All unsaved data will be lost."):
            # Reset all variables
            self.data = None
            self.X_train = None
            self.X_test = None
            self.y_train = None
            self.y_test = None
            self.models = {}
            self.results = {}
            self.vectorizer = None
            self.scaler = None
            
            # Reset dataset info
            self.dataset_info = {
                'name': 'None',
                'rows': 0,
                'columns': 0,
                'target': 'None',
                'type': 'None'
            }
            
            # Clear all text areas
            for text_widget in [self.data_text, self.results_text, self.test_results]:
                text_widget.delete(1.0, tk.END)
            
            # Clear chart frame
            for widget in self.chart_frame.winfo_children():
                widget.destroy()
            
            # Reset target combo
            self.target_combo['values'] = []
            self.target_var.set('')
            
            # Reset dataset display
            self.update_dataset_display()
            
            # Reset to first tab
            self.notebook.select(0)
            
            # Load sample dataset
            self.load_sample_dataset()
            
            self.update_status("Dashboard reset successfully!", 0)
            messagebox.showinfo("Reset Complete", "Dashboard has been reset to initial state.")


def main():
    """Main function to run the ML Dashboard"""
    print("=" * 70)
    print("🤖 MACHINE LEARNING DASHBOARD - TASK 4")
    print("=" * 70)
    print("\nFeatures:")
    print("1. 🎨 Advanced GUI with dark theme")
    print("2. 📊 Multiple ML algorithms support")
    print("3. 📈 Real-time visualizations")
    print("4. 🧪 Interactive model testing")
    print("5. 💾 Model saving and exporting")
    print("6. 📤 Comprehensive report generation")
    print("=" * 70)
    
    # Check required packages
    required_packages = ['scikit-learn', 'pandas', 'numpy', 'matplotlib', 'seaborn', 'joblib']
    
    print("Checking required packages...")
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
            print(f"✅ {package} is installed")
        except ImportError:
            print(f"❌ {package} is NOT installed")
            print(f"   Run: pip install {package}")
    
    print("\n" + "=" * 70)
    print("Starting ML Dashboard...")
    
    # Create and run application
    root = tk.Tk()
    app = MLDashboard(root)
    root.mainloop()


if __name__ == "__main__":
    main()