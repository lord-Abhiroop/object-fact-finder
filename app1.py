
import json
import streamlit as st
from PIL import Image
from pydantic import BaseModel, Field
from groq import Groq
from dotenv import load_dotenv
from transformers import pipeline

# =====================================================================
# 1. STREAMLIT CONFIG & PAGE LAYOUT
# =====================================================================
st.set_page_config(page_title="Object Fact Finder", page_icon="🚀", layout="centered")

st.title("🚀 Smart Object Fact Finder")
st.markdown("Upload any image, and our vision model will pinpoint the object and generate a fun fact instantly!")

# =====================================================================
# 2. DATA CONTRACT SCHEMAS
# =====================================================================
class MachineOutput(BaseModel):
    object_name: str = Field(description="The name of the object")
    fun_fact: str = Field(description="A random interesting fact about this object")

# =====================================================================
# 3. GLOBAL INITIALIZATION (Cached so it loads ONCE into memory)
# =====================================================================
@st.cache_resource
def load_vision_model():
    # Caching prevents the model from reloading on every button click!
    return pipeline("image-classification", model="google/vit-base-patch16-224")

classifier = load_vision_model()

load_dotenv()
client = Groq()
ACTIVE_MODEL = "llama-3.3-70b-versatile"
schema_blueprint = json.dumps(MachineOutput.model_json_schema())

# =====================================================================
# 4. STREAMLIT USER INTERFACE (UPLOADER DRAWER)
# =====================================================================
uploaded_file = st.file_uploader("Choose an image file...", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    # Open and display the uploaded user image inside the dashboard browser
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Your Uploaded Image", use_container_width=True)
    
    # Add a clean processing execution trigger button
    if st.button("Analyze Image & Generate Fact"):
        with st.spinner("🤖 Vision model evaluating pixels..."):
            # 💡 Step A: Local Vision Inference
            vision_outputs = classifier(image)
            userinput = vision_outputs[0]['label']
            
        with st.spinner("⚡ Fetching structured insights from Groq Cloud..."):
            # 💡 Step B: Formulating the universal human normalization prompts
            messages = [
                {
                    "role": "system",
                    "content": (
                        f"You are a structured data generator. Analyze the input and respond strictly "
                        f"with a valid JSON object matching this schema layout: {schema_blueprint}\n\n"
                        f"UNIVERSAL USER EXPERIENCE RULE:\n"
                        f"The input comes from a strict machine vision classifier that often outputs "
                        f"overly technical or literal jargon (e.g., 'desktop computer', 'cellular telephone', 'notebook computer').\n\n"
                        f"Your job is to act as a universal human translator. Convert the 'object_name' into the "
                        f"most common, casual, everyday terms used by ordinary human beings (e.g., 'CPU' or 'Gaming PC', 'Smartphone', 'Laptop')."
                    )
                },
                {
                    "role": "user",
                    "content": f"Tell a random fun fact about this object: {userinput}"
                }
            ]
            
            # Fire data pipeline to Groq
            response = client.chat.completions.create(
                model=ACTIVE_MODEL,
                messages=messages,
                response_format={"type": "json_object"} 
            )
            
            # 💡 Step C: Validate JSON data packet string
            final_validated_output = MachineOutput.model_validate_json(response.choices[0].message.content)
            
        # 💡 Step D: Streamlit Visual Presentation Elements
        st.success("Target Data Contract Matched Perfectly!")
        
        st.subheader(f"📦 Detected Object: `{final_validated_output.object_name}`")
        st.write(f"💡 **Fun Fact:** {final_validated_output.fun_fact}")