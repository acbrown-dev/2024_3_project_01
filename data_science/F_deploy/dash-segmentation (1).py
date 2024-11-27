# Updated App Code
# Updated App Code
import dash
from dash import dcc, html, Input, Output, State, ctx, ALL
from dash import dcc, html, Input, Output, State, ctx, ALL
import dash_bootstrap_components as dbc
import numpy as np
from PIL import Image
import io
import base64
import uuid
import uuid

# Initialize Dash app
app = dash.Dash(__name__, 
    external_stylesheets=[dbc.themes.BOOTSTRAP],
    meta_tags=[{'name': 'viewport', 'content': 'width=device-width, initial-scale=1'}]
)

# Custom CSS
app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>Image Segmentation</title>
        {%favicon%}
        {%css%}
        <style>
            body {
                margin: 0;
                background: linear-gradient(135deg, #1a365d 0%, #2d3748 100%);
                min-height: 100vh;
                padding: 2rem;
            }
            .image-card {
                background: rgba(255, 255, 255, 0.1);
                backdrop-filter: blur(12px);
                border-radius: 1rem;
                padding: 1.5rem;
                box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37);
                border: 1px solid rgba(255, 255, 255, 0.18);
                height: 100%;
            }
            .image-container {
                aspect-ratio: 1;
                border-radius: 0.5rem;
                overflow: hidden;
                background: rgba(0, 0, 0, 0.2);
            }
            .title {
                color: white;
                text-align: center;
                margin-bottom: 2rem;
                font-size: 2.5rem;
                font-weight: bold;
                text-shadow: 2px 2px 4px rgba(0,0,0,0.5);
            }
            .image-title {
                color: white;
                margin-bottom: 1rem;
                font-size: 1.25rem;
                font-weight: bold;
            }
            .uploaded-images {
                display: flex;
                flex-wrap: wrap;
                gap: 1rem;
                margin-top: 1rem;
            }
            .uploaded-image {
                width: 100px;
                height: 100px;
                object-fit: cover;
                border-radius: 0.5rem;
                border: 1px solid rgba(255, 255, 255, 0.2);
                box-shadow: 0 4px 6px rgba(0, 0, 0, 0.2);
            }
            .image-history-item {
                position: relative;
                display: inline-block;
                margin-top: 20px;
                margin-right: 10px;
                padding: 1.5rem;
                gap: 1rem;
            }
            .remove-btn {
                position: absolute;
                top: 0;
                right: 0;
                background: red;
                color: white;
                border: none;
                border-radius: 50%;
                width: 20px;
                height: 20px;
                cursor: pointer;
                font-size: 12px;
            }
            .uploaded-images {
                display: flex;
                flex-wrap: wrap;
                gap: 1rem;
                margin-top: 1rem;
            }
            .uploaded-image {
                width: 100px;
                height: 100px;
                object-fit: cover;
                border-radius: 0.5rem;
                border: 1px solid rgba(255, 255, 255, 0.2);
                box-shadow: 0 4px 6px rgba(0, 0, 0, 0.2);
            }
            .image-history-item {
                position: relative;
                display: inline-block;
                margin-top: 20px;
                margin-right: 10px;
                padding: 1.5rem;
                gap: 1rem;
            }
            .remove-btn {
                position: absolute;
                top: 0;
                right: 0;
                background: red;
                color: white;
                border: none;
                border-radius: 50%;
                width: 20px;
                height: 20px;
                cursor: pointer;
                font-size: 12px;
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
'''

# Updated helper function for base64 encoding to download as a file
def generate_download_href(image_data, filename="segmentation_result.png"):
    return f"data:image/png;base64,{base64.b64encode(image_data).decode()}", filename

# Function to convert image to base64
def pil_image_to_base64(img):
    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buffered.getvalue()).decode()}"
# Updated helper function for base64 encoding to download as a file
def generate_download_href(image_data, filename="segmentation_result.png"):
    return f"data:image/png;base64,{base64.b64encode(image_data).decode()}", filename

# Function to convert image to base64
def pil_image_to_base64(img):
    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buffered.getvalue()).decode()}"

def decode_image(content):
    _, content_string = content.split(',')
    return Image.open(io.BytesIO(base64.b64decode(content_string)))

def decode_image(content):
    _, content_string = content.split(',')
    return Image.open(io.BytesIO(base64.b64decode(content_string)))

# Proxy class for segmentation
class ProxySegmentationModel:
    def segment(self, image):
        return Image.fromarray(np.random.randint(0, 255, (400, 400), dtype=np.uint8))

# Create model instance
model = ProxySegmentationModel()

# Helper functions
def decode_base64_to_image(base64_str):
    """Decode a base64 string to a PIL Image."""
    base64_str = base64_str.split(",")[1]  # Remove the data:image/...;base64, prefix
    img_data = base64.b64decode(base64_str)
    return Image.open(io.BytesIO(img_data))

def encode_image_to_base64(image_path):
    """Encode an image file to a base64 string."""
    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"

# placeholder for our own work
def segmentation_algorithm(original_img, mask_img):
    """Perform a dummy segmentation by combining the original image and the mask."""
    original_np = np.array(original_img)
    mask_np = np.array(mask_img)

    # Ensure dimensions match
    if original_np.shape != mask_np.shape:
        mask_np = np.resize(mask_np, original_np.shape)

    # Dummy segmentation logic: Blend original and mask
    segmented_np = np.where(mask_np > 128, original_np, 0)

    # Convert back to PIL Image
    return Image.fromarray(segmented_np.astype(np.uint8))


# Layout
# Helper functions
def decode_base64_to_image(base64_str):
    """Decode a base64 string to a PIL Image."""
    base64_str = base64_str.split(",")[1]  # Remove the data:image/...;base64, prefix
    img_data = base64.b64decode(base64_str)
    return Image.open(io.BytesIO(img_data))

def encode_image_to_base64(image_path):
    """Encode an image file to a base64 string."""
    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"

# placeholder for our own work
def segmentation_algorithm(original_img, mask_img):
    """Perform a dummy segmentation by combining the original image and the mask."""
    original_np = np.array(original_img)
    mask_np = np.array(mask_img)

    # Ensure dimensions match
    if original_np.shape != mask_np.shape:
        mask_np = np.resize(mask_np, original_np.shape)

    # Dummy segmentation logic: Blend original and mask
    segmented_np = np.where(mask_np > 128, original_np, 0)

    # Convert back to PIL Image
    return Image.fromarray(segmented_np.astype(np.uint8))


# Layout
app.layout = html.Div([
    html.H1("Image Segmentation Dashboard", className="title"),


    dbc.Row([
        # Original Image Panel
        # Original Image Panel
        dbc.Col([
            html.Div([
                html.H5("Original Image", className="image-title"),
                html.Div([
                    html.Img(
                        id="original-image",
                        style={'width': '100%', 'height': '100%', 'object-fit': 'cover'}
                    )
                ], className="image-container"),
                html.Div([
                    dcc.Upload(
                        id='upload-original-image',
                        children=dbc.Button(
                            "Upload Original Image",
                            color="primary",
                            className="mt-2",
                            style={'font-weight': 'bold'}
                        ),
                        accept="image/*",
                        multiple=False
                    ),
                    html.Div(id="original-image-history", className="image-history", style={'margin-top': '10px', 'margin-bottom': '10px'})
                ])
            ], className="image-card")
        ], width=4),

        # Mask Image Panel

        # Mask Image Panel
        dbc.Col([
            html.Div([
                html.H5("Mask Image", className="image-title"),
                html.Div([
                    html.Img(
                        id="mask-image",
                        style={'width': '100%', 'height': '100%', 'object-fit': 'cover'}
                    )
                ], className="image-container"),
                html.Div([
                    dcc.Upload(
                        id='upload-mask-image',
                        children=dbc.Button(
                            "Upload Mask Image",
                            color="primary",
                            className="mt-2",
                            style={'font-weight': 'bold'}
                        ),
                        accept="image/*",
                        multiple=False
                    ),
                    html.Div(id="mask-image-history", className="image-history", style={'margin-top': '10px', 'margin-bottom': '10px'})
                ])
            ], className="image-card")
        ], width=4),

        # Segmentation Result Panel

        # Segmentation Result Panel
        dbc.Col([
            html.Div([
                html.H5("Segmentation Result", className="image-title"),
                html.Div([
                    html.Img(
                        id="segmentation-result",
                        style={'width': '100%', 'height': '100%', 'object-fit': 'cover'}
                    )
                ], className="image-container"),
                dbc.Button(
                    "Show Segmentation Result",
                    id="segment-button",
                    color="success",
                    className="mt-2",
                    style={
                        'padding': '0.75rem 1.5rem',
                        'font-weight': 'bold',
                        'box-shadow': '0 4px 6px rgba(0, 0, 0, 0.1)'
                    }
                ),
                html.Div(id="error-message", style={"color": "red", "margin-top": "1rem"}),
                dbc.Button("Save Segmentation Result", id="save-button", color="info", className="mt-2", disabled=True, href="")
            ], className="image-card")
        ], width=4)
    ])
])



@app.callback(
    [Output("original-image", "src"),
     Output("original-image-history", "children"),
     Output("mask-image", "src"),
     Output("mask-image-history", "children")],
    [Input("upload-original-image", "contents"),
     Input("upload-mask-image", "contents"),
     Input({"type": "remove-image", "category": ALL, "index": ALL}, "n_clicks"),
     Input({"type": "image-history-item", "category": ALL, "index": ALL}, "n_clicks")],
    [State("original-image-history", "children"),
     State("mask-image-history", "children")]
)
def update_images(upload_original, upload_mask, remove_clicks, select_clicks, original_history, mask_history):
    ctx_trigger = ctx.triggered_id  # Identify the triggered input
    if not original_history:
        original_history = []
    if not mask_history:
        mask_history = []

    # Initialize return values
    original_src = dash.no_update
    mask_src = dash.no_update

    # Handle image upload
    if ctx_trigger == "upload-original-image" and upload_original:
        img_element = html.Div([
            html.Img(src=upload_original, className="uploaded-image"),
            html.Button("X", className="remove-btn", id={"type": "remove-image", "category": "original", "index": len(original_history)})
        ], className="image-history-item", id={"type": "image-history-item", "category": "original", "index": len(original_history)})
        original_history.append(img_element)
        original_src = upload_original

    if ctx_trigger == "upload-mask-image" and upload_mask:
        img_element = html.Div([
            html.Img(src=upload_mask, className="uploaded-image"),
            html.Button("X", className="remove-btn", id={"type": "remove-image", "category": "mask", "index": len(mask_history)})
        ], className="image-history-item", id={"type": "image-history-item", "category": "mask", "index": len(mask_history)})
        mask_history.append(img_element)
        mask_src = upload_mask

    # Handle image deletion
    if ctx_trigger and isinstance(ctx_trigger, dict) and ctx_trigger["type"] == "remove-image":
        category = ctx_trigger["category"]
        idx = ctx_trigger["index"]
        if category == "original":
            if idx < len(original_history):
                original_history.pop(idx)
                # Update `id` attributes to maintain sequential indices
                for i, item in enumerate(original_history):
                    item["props"]["id"] = {"type": "image-history-item", "category": "original", "index": i}
                    item["props"]["children"][1]["props"]["id"] = {"type": "remove-image", "category": "original", "index": i}
                original_src = original_history[-1]["props"]["children"][0]["props"]["src"] if original_history else None
        elif category == "mask":
            if idx < len(mask_history):
                mask_history.pop(idx)
                for i, item in enumerate(mask_history):
                    item["props"]["id"] = {"type": "image-history-item", "category": "mask", "index": i}
                    item["props"]["children"][1]["props"]["id"] = {"type": "remove-image", "category": "mask", "index": i}
                mask_src = mask_history[-1]["props"]["children"][0]["props"]["src"] if mask_history else None

    # Handle image selection
    if ctx_trigger and isinstance(ctx_trigger, dict) and ctx_trigger["type"] == "image-history-item":
        category = ctx_trigger["category"]
        idx = ctx_trigger["index"]
        if category == "original" and idx < len(original_history):
            original_src = original_history[idx]["props"]["children"][0]["props"]["src"]
        elif category == "mask" and idx < len(mask_history):
            mask_src = mask_history[idx]["props"]["children"][0]["props"]["src"]

    return original_src, original_history, mask_src, mask_history


# Callback for segmentation
@app.callback(
    Output("segmentation-result-image", "src"),
    [Input("segmentation-result-button", "n_clicks")],
    [State("original-image", "src"), State("mask-image", "src")],
)
def perform_segmentation(n_clicks, original_src, mask_src):
    if not n_clicks or not original_src or not mask_src:
        raise dash.exceptions.PreventUpdate

    # Decode the base64 images
    original_img = decode_base64_to_image(original_src)
    mask_img = decode_base64_to_image(mask_src)

    # Perform segmentation (replace this with your actual algorithm)
    segmentation_result = segmentation_algorithm(original_img, mask_img)

    # Save the result image
    result_path = "segmentation_result.png"
    segmentation_result.save(result_path)

    # Encode the result image back to base64 for display
    encoded_result = encode_image_to_base64(result_path)

    return encoded_result

if __name__ == '__main__':
    app.run_server(debug=True)