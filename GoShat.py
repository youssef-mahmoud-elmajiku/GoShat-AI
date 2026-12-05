import os
import sys
import threading
import customtkinter as ctk

try:
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    print("يرجى تثبيت المكاتب المطلوبة أولاً عبر الأمر:")
    print("pip install pandas scikit-learn customtkinter")
    sys.exit(1)

# إعدادات مظهر الواجهة
ctk.set_appearance_mode("dark")  # الوضع المظلم
ctk.set_default_color_theme("blue")  # الثيم الأزرق للأزرار

DATASET_PATH = "dataset.csv"

class GoShatApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        
        self.title("GoShat - ML Assistant 🤖")
        self.geometry("600x700")
        self.resizable(False, False)
        
        # متغيرات النموذج
        self.df = None
        self.vectorizer = None
        self.questions_vectors = None
        
        self.setup_ui()
        
        # تحميل البيانات في الخلفية حتى لا تعلق الواجهة
        threading.Thread(target=self.load_and_train_model).start()
        
    def setup_ui(self):
        # العنوان الرئيسي
        self.header = ctk.CTkLabel(self, text="GoShat - مساعد الذكاء الاصطناعي", font=("Arial", 20, "bold"))
        self.header.pack(pady=10)
        
        # منطقة المحادثة (Scrollable Frame)
        self.chat_frame = ctk.CTkScrollableFrame(self, width=550, height=500, corner_radius=15, fg_color="#1E1E1E")
        self.chat_frame.pack(pady=10, padx=20, fill="both", expand=True)
        
        # إرسال رسالة الترحيب
        self.add_message("GoShat", "جاري تهيئة نموذج الذكاء الاصطناعي (قد يستغرق بعض الوقت لأول مرة)...", "bot")
        
        # منطقة الإدخال بالأسفل
        self.input_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.input_frame.pack(pady=15, padx=20, fill="x")
        
        self.entry = ctk.CTkEntry(self.input_frame, placeholder_text="اكتب سؤالك هنا...", width=450, height=45, font=("Arial", 16))
        self.entry.pack(side="right", padx=(10, 0))
        self.entry.bind("<Return>", lambda event: self.send_message())  # إرسال عند ضغط Enter
        
        self.send_btn = ctk.CTkButton(self.input_frame, text="إرسال", width=90, height=45, font=("Arial", 16, "bold"), command=self.send_message, state="disabled")
        self.send_btn.pack(side="left")

    def load_and_train_model(self):
        if not os.path.exists(DATASET_PATH):
            self.add_message("GoShat", f"خطأ: لم يتم العثور على ملف '{DATASET_PATH}'", "error")
            return
            
        try:
            self.df = pd.read_csv(DATASET_PATH)
            if 'Question' not in self.df.columns or 'Answer' not in self.df.columns:
                self.add_message("GoShat", "خطأ: يجب أن يحتوي الملف على عمودين باسم Question و Answer", "error")
                return
                
            self.vectorizer = TfidfVectorizer()
            self.questions_vectors = self.vectorizer.fit_transform(self.df['Question'].fillna(''))
            
            # تحديث الواجهة بعد انتهاء التحميل
            self.add_message("GoShat", "تم التحميل بنجاح! أنا جاهز للإجابة على أسئلتك. 🤖", "bot")
            self.send_btn.configure(state="normal")  # تفعيل زر الإرسال
            
        except Exception as e:
            self.add_message("GoShat", f"حدث خطأ أثناء تحميل البيانات: {e}", "error")

    def add_message(self, sender, text, msg_type):
        """دالة لإضافة فقاعة المحادثة للشاشة"""
        # تحديد الألوان حسب المرسل
        if msg_type == "user":
            bg_color = "#005C4B" # أخضر للمستخدم
            text_color = "white"
            align = "w" # يمين
            pad_x = (50, 5)
        elif msg_type == "error":
            bg_color = "#7A1C1C" # أحمر للخطأ
            text_color = "white"
            align = "e" # يسار
            pad_x = (5, 50)
        else:
            bg_color = "#2C2C2C" # رمادي للبوت
            text_color = "white"
            align = "e" # يسار
            pad_x = (5, 50)
            
        msg_label = ctk.CTkLabel(
            self.chat_frame, 
            text=f"{text} ", 
            fg_color=bg_color,
            text_color=text_color,
            corner_radius=10,
            wraplength=400,
            justify="right" if msg_type == "user" else "left",
            font=("Arial", 15),
            padx=10,
            pady=10
        )
        msg_label.pack(anchor=align, padx=pad_x, pady=5)
        
        # تمرير الشاشة للأسفل تلقائياً
        self.chat_frame._parent_canvas.yview_moveto(1.0)

    def send_message(self):
        user_text = self.entry.get().strip()
        if not user_text:
            return
            
        # إظهار رسالة المستخدم
        self.entry.delete(0, 'end')
        self.add_message("أنت", user_text, "user")
        
        # التفكير واستخراج الإجابة
        self.get_answer(user_text)
        
    def get_answer(self, user_input):
        if self.vectorizer is None or self.questions_vectors is None:
            self.add_message("GoShat", "عذراً، النموذج لم يكتمل تحميله بعد.", "error")
            return
            
        try:
            user_vector = self.vectorizer.transform([user_input])
            similarities = cosine_similarity(user_vector, self.questions_vectors)
            
            best_match_index = similarities.argmax()
            best_match_score = similarities[0, best_match_index]
            
            if best_match_score > 0.15:
                best_answer = self.df.iloc[best_match_index]['Answer']
                self.add_message("GoShat", best_answer, "bot")
            else:
                self.add_message("GoShat", "عذراً، لا أملك إجابة في قاعدة بياناتي عن هذا السؤال. يرجى توضيح السؤال أكثر.", "bot")
                
        except Exception as e:
            self.add_message("GoShat", f"حدث خطأ أثناء معالجة السؤال: {e}", "error")

if __name__ == "__main__":
    app = GoShatApp()
    app.mainloop()
