import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration


def caption_image(image_file: str):
    
    img = Image.open(image_file).convert("RGB")

    processor = BlipProcessor.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )
    model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )

    inputs = processor(images=img, return_tensors="pt")

    with torch.no_grad():
        generated_ids = model.generate(**inputs)

    description = processor.decode(
        generated_ids[0],
        skip_special_tokens=True
    )

    print(f"image file : {image_file}")
    print(f"caption    : {description}")


def main():
    image_path = "3test3.jpg"
    caption_image(image_path)


if __name__ == "__main__":
    main()
