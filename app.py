import streamlit as st
import pickle
import nltk
import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

nltk.download('punkt')
nltk.download('stopwords')

# Load the models and label encoder
clf = pickle.load(open('clf.pkl', 'rb'))
tfidf = pickle.load(open('tfidf.pkl', 'rb'))
le = pickle.load(open('label_encoder.pkl', 'rb'))

def clean_resume(cl_txt):
    if not isinstance(cl_txt, str):
        return ""
    txt = re.sub('http\S+\s*', ' ', cl_txt)  # remove URLs
    txt = re.sub('RT|cc', ' ', txt)  # remove RT and cc
    txt = re.sub('#\S+', '', txt)  # remove hashtags
    txt = re.sub('@\S+', '  ', txt)  # remove mentions
    txt = re.sub('[%s]' % re.escape("""!"$%&'()*+,-./:;<=>?@[\]^_`{|}~"""), ' ', txt)  # remove punctuations
    txt = re.sub(r'[^\x00-\x7F]+', ' ', txt)  # remove non-ASCII characters
    txt = re.sub('\s+', ' ', txt)  # remove extra whitespace
    return txt.strip()

def predict_resume_category(text):
    if not text or not text.strip():
        return None, "Empty text provided"
    
    cleaned_text = clean_resume(text)
    if not cleaned_text:
        return None, "No valid content after cleaning"
    
    try:
        # Transform the text using TF-IDF
        features = tfidf.transform([cleaned_text])
        
        # Check if we have any features
        if features.nnz == 0:
            return None, "No meaningful words found in the text"
        
        # Make prediction
        pred_id = clf.predict(features)[0]
        category = le.inverse_transform([pred_id])[0]
        return category, None
        
    except Exception as e:
        return None, f"Error in prediction: {str(e)}"

def main():
    st.title("Resume Screening App")
    st.write("Upload a resume file (PDF, DOCX, or TXT) to predict its category")
    upload_file = st.file_uploader("Upload Resume", type=["pdf", "docx", "txt"], key="resume_uploader")

    if upload_file is not None:
        try:
            # Read file content
            resume_bytes = upload_file.read()
            
            # Check if file is empty
            if len(resume_bytes) == 0:
                st.error("Error: The uploaded file is empty. Please upload a file with content.")
                return
                
            # Try to decode the content
            try:
                resume_text = resume_bytes.decode('utf-8', errors='ignore')
            except UnicodeDecodeError:
                resume_text = resume_bytes.decode('latin-1', errors='ignore')
            
            # Remove any null bytes
            resume_text = resume_text.replace('\x00', '')
            
            # Check if there's actual content after cleaning
            cleaned_text = resume_text.strip()
            if not cleaned_text:
                st.error("Error: The uploaded file contains no readable text.")
                return
                
            # Get prediction
            category_name, error_msg = predict_resume_category(cleaned_text)
            
            if error_msg:
                st.error(f"Error: {error_msg}")
                st.info("Please upload a resume with valid text content.")
                return
                
            # Only show results if we have valid content
            st.success(f"✅ The predicted category is: {category_name}")
            
            # Show warning for short content
            if len(cleaned_text) < 50:
                st.warning("⚠️ Warning: The uploaded file contains very little text. This may affect prediction accuracy.")
                
            # Only show processed text if we actually have content
            if len(cleaned_text) > 0:
                with st.expander("Show processed text"):
                    st.text(clean_resume(resume_text))
                    
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")
            st.info("Please ensure you're uploading a valid text-based file.")

if __name__ == '__main__':
    main()