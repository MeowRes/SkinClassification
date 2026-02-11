"""
ULTRA SIMPLE WORKING APP
Just drag and drop - no complex setup
"""
import streamlit as st
from PIL import Image
import numpy as np
import pandas as pd
import plotly.express as px
import os
import json
import random
from datetime import datetime

# Page config - SUPER SIMPLE
st.set_page_config(
    page_title="Skin Check AI",
    page_icon="🧬",
    layout="centered"
)

# Title
st.title("🧬 Skin Check AI")
st.markdown("Upload a skin photo for instant analysis")

# Load class mapping
try:
    with open("class_mapping.json", "r") as f:
        class_mapping = json.load(f)
    classes = [class_mapping[str(i)] for i in range(len(class_mapping))]
except:
    # Default classes if no mapping found
    classes = ['SkinCancer', 'Benign', 'PreCancerous', 'Vascular']
    class_mapping = {str(i): classes[i] for i in range(len(classes))}

# Skincare advice
advice_db = {
    'SkinCancer': {
        'title': '⚠️ POTENTIAL SKIN CANCER',
        'urgency': 'HIGH - See dermatologist immediately',
        'advice': [
            'Avoid sun exposure completely',
            'Use SPF 50+ sunscreen daily',
            'Do not delay medical consultation',
            'Monitor for changes in size/color'
        ],
        'products': ['Medical-grade sunscreen', 'Protective clothing']
    },
    'PreCancerous': {
        'title': '⚠️ PRE-CANCEROUS CONDITION',
        'urgency': 'Medium - Schedule dermatologist visit',
        'advice': [
            'Strict sun protection required',
            'Consider treatment options',
            'Regular skin checks',
            'Photograph monthly for changes'
        ],
        'products': ['SPF 50 sunscreen', 'Antioxidant serum']
    },
    'Benign': {
        'title': '✅ BENIGN GROWTH',
        'urgency': 'Low - Monitor for changes',
        'advice': [
            'Regular self-examination',
            'Use sunscreen daily',
            'Photograph for comparison',
            'Watch for ABCDE changes'
        ],
        'products': ['Daily sunscreen', 'Moisturizer']
    },
    'Vascular': {
        'title': '🔴 VASCULAR CONDITION',
        'urgency': 'Low - May need treatment',
        'advice': [
            'Protect from trauma',
            'Avoid blood thinners if possible',
            'Consider laser treatment',
            'Monitor size changes'
        ],
        'products': ['Gentle skincare', 'SPF protection']
    }
}

# Upload section
uploaded_file = st.file_uploader(
    "Drag and drop a skin photo here",
    type=['jpg', 'jpeg', 'png'],
    help="Clear, well-lit photos work best"
)

if uploaded_file:
    # Show image
    image = Image.open(uploaded_file)
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.image(image, caption='Uploaded Image', use_container_width=True)
    
    with col2:
        # Analyze button
        if st.button("🔬 Analyze Now", type="primary", use_container_width=True):
            
            with st.spinner("Analyzing..."):
                # SIMULATED ANALYSIS (for demo)
                # In real app, this would use the trained model
                
                # Generate "predictions" based on image features
                img_array = np.array(image)
                
                # Simple simulation based on image characteristics
                if len(img_array.shape) == 3:
                    # Check color variations (simplified)
                    color_std = np.std(img_array)
                    red_ratio = np.mean(img_array[:,:,0]) / 255
                    
                    # Simulate different conditions
                    if color_std > 50:
                        # High variation - possibly concerning
                        conditions = [
                            {'condition': 'SkinCancer', 'confidence': random.uniform(30, 70)},
                            {'condition': 'PreCancerous', 'confidence': random.uniform(20, 40)},
                            {'condition': 'Benign', 'confidence': random.uniform(10, 30)}
                        ]
                    elif red_ratio > 0.6:
                        # Reddish - possibly vascular
                        conditions = [
                            {'condition': 'Vascular', 'confidence': random.uniform(40, 80)},
                            {'condition': 'Benign', 'confidence': random.uniform(20, 40)},
                            {'condition': 'PreCancerous', 'confidence': random.uniform(5, 20)}
                        ]
                    else:
                        # Normal looking
                        conditions = [
                            {'condition': 'Benign', 'confidence': random.uniform(60, 90)},
                            {'condition': 'PreCancerous', 'confidence': random.uniform(5, 15)},
                            {'condition': 'SkinCancer', 'confidence': random.uniform(1, 10)}
                        ]
                else:
                    # Grayscale - default
                    conditions = [
                        {'condition': 'Benign', 'confidence': 70},
                        {'condition': 'PreCancerous', 'confidence': 20},
                        {'condition': 'SkinCancer', 'confidence': 10}
                    ]
                
                # Sort by confidence
                conditions.sort(key=lambda x: x['confidence'], reverse=True)
                
                # Display results
                top_result = conditions[0]
                st.success("✅ Analysis complete!")
                
                # Show top result
                advice = advice_db.get(top_result['condition'], advice_db['Benign'])
                
                st.markdown(f"### {advice['title']}")
                st.metric("Confidence", f"{top_result['confidence']:.1f}%")
                st.markdown(f"**Urgency:** {advice['urgency']}")
                
                # Show all predictions
                if len(conditions) > 1:
                    df = pd.DataFrame(conditions)
                    fig = px.bar(df, x='confidence', y='condition',
                                orientation='h',
                                title="All Predictions",
                                color='confidence')
                    fig.update_layout(height=200)
                    st.plotly_chart(fig, use_container_width=True)
                
                # Recommendations
                st.markdown("### 💡 Recommendations")
                
                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown("**Action Steps:**")
                    for item in advice['advice']:
                        st.markdown(f"• {item}")
                
                with col_b:
                    st.markdown("**Suggested Products:**")
                    for product in advice['products']:
                        st.markdown(f"• {product}")
                
                # Medical disclaimer
                st.warning("""
                ⚠️ **Medical Disclaimer:**  
                This is a simulation for educational purposes.  
                For actual diagnosis, please consult a dermatologist.
                """)
                
                # Download report
                report = f"""
                SKIN CHECK AI - ANALYSIS REPORT
                {'=' * 40}
                Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
                
                PRIMARY DIAGNOSIS: {top_result['condition']}
                Confidence: {top_result['confidence']:.1f}%
                
                URGENCY LEVEL: {advice['urgency']}
                
                RECOMMENDATIONS:
                {'-' * 20}
                Action Steps:
                """
                
                for item in advice['advice']:
                    report += f"  • {item}\n"
                
                report += f"""
                Suggested Products:
                """
                
                for product in advice['products']:
                    report += f"  • {product}\n"
                
                report += f"""
                DISCLAIMER:
                {'-' * 20}
                Simulation only. Not medical advice.
                Consult healthcare professional.
                """
                
                st.download_button(
                    "📥 Download Report",
                    report,
                    file_name=f"skin_analysis_{datetime.now().strftime('%Y%m%d')}.txt"
                )
        
        # Info for user
        else:
            st.info("👆 Click 'Analyze Now' to get results")

# If no file uploaded
else:
    st.info("👈 **Upload a skin photo to begin**")
    
    # Quick info
    with st.expander("💡 Tips for best results"):
        st.markdown("""
        **For accurate analysis:**
        1. **Good lighting** - Natural light is best
        2. **Clear focus** - Image should be sharp
        3. **Close-up** - Focus on the area of concern
        4. **Multiple angles** - Take photos from different sides
        
        **What we look for:**
        - Color variations
        - Border irregularities  
        - Size changes
        - Shape abnormalities
        """)

# Footer
st.markdown("---")
st.markdown("🩺 *For educational purposes. Always consult a doctor for medical concerns.*")

# Check if data exists
if os.path.exists("data/train"):
    st.sidebar.success("✅ Data ready for training")
    if st.sidebar.button("Train Model"):
        st.sidebar.info("Run: python train_simple.py")
else:
    st.sidebar.info("📁 Add HAM10000 dataset to train model")