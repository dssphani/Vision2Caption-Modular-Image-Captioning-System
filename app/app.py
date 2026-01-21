import streamlit as st
from PIL import Image

st.title("Vision2Caption")

uploaded = st.file_uploader("Upload an image", type=["jpg", "png"])

mock_captions = {
    "image1.jpg": "A woman walking with a child on a wooden pier",
    "image2.jpg": "A woman taking a photograph of a dog at night",
    "image3.jpg": "A stack of stones balanced near a river"
}

if uploaded:
    image = Image.open(uploaded)
    st.image(image, caption="Uploaded Image")

    caption = mock_captions.get(uploaded.name, "A scenic image")
    st.subheader("Generated Caption")
    st.write(caption)
