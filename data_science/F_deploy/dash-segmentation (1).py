import dash
from dash import dcc, html, Input, Output
import dash_bootstrap_components as dbc
import numpy as np
from PIL import Image
import io
import base64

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

# Function to create a dummy image
def create_dummy_image(width=400, height=400, color='blue'):
    img = Image.new('RGB', (width, height), color)
    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buffered.getvalue()).decode()}"

# Proxy class for segmentation
class ProxySegmentationModel:
    def segment(self, image):
        return Image.fromarray(np.random.randint(0, 255, (400, 400), dtype=np.uint8))

# Create model instance
model = ProxySegmentationModel()

# App layout
app.layout = html.Div([
    # Title
    html.H1("Image Segmentation Dashboard", className="title"),
    
    # Images Row
    dbc.Row([
        # Original Image
        dbc.Col([
            html.Div([
                html.H5("Original Image", className="image-title"),
                html.Div([
                    html.Img(
                        id="original-image",
                        src=create_dummy_image(color='lightblue'),
                        style={'width': '100%', 'height': '100%', 'object-fit': 'cover'}
                    )
                ], className="image-container")
            ], className="image-card")
        ], width=4),
        
        # Mask Image
        dbc.Col([
            html.Div([
                html.H5("Mask Image", className="image-title"),
                html.Div([
                    html.Img(
                        id="mask-image",
                        src=create_dummy_image(color='lightgreen'),
                        style={'width': '100%', 'height': '100%', 'object-fit': 'cover'}
                    )
                ], className="image-container")
            ], className="image-card")
        ], width=4),
        
        # Segmentation Result
        dbc.Col([
            html.Div([
                html.H5("Segmentation Result", className="image-title"),
                html.Div([
                    html.Img(
                        id="segmentation-result",
                        style={'width': '100%', 'height': '100%', 'object-fit': 'cover'}
                    )
                ], className="image-container")
            ], className="image-card")
        ], width=4)
    ], className="mb-4"),
    
    # Buttons
    dbc.Row([
        dbc.Col([
            html.Div([
                dbc.Button(
                    "Show Segmentation Result",
                    id="segment-button",
                    color="success",
                    className="me-2",
                    style={
                        'padding': '0.75rem 1.5rem',
                        'font-weight': 'bold',
                        'box-shadow': '0 4px 6px rgba(0, 0, 0, 0.1)'
                    }
                ),
                dbc.Button(
                    "View Research Paper",
                    color="light",
                    href="#",
                    style={
                        'padding': '0.75rem 1.5rem',
                        'font-weight': 'bold',
                        'background': 'rgba(255, 255, 255, 0.1)',
                        'border': '1px solid rgba(255, 255, 255, 0.2)',
                        'color': 'white'
                    }
                )
            ], className="d-flex justify-content-center")
        ], width=12)
    ])
])

# Callback for segmentation
@app.callback(
    Output('segmentation-result', 'src'),
    Input('segment-button', 'n_clicks')
)
def update_segmentation_result(n_clicks):
    if n_clicks is None:
        return dash.no_update
    
    # Create dummy segmentation result
    result = model.segment(None)
    
    # Convert to base64
    buffered = io.BytesIO()
    result.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    
    return f"data:image/png;base64,{img_str}"

if __name__ == '__main__':
    app.run_server(debug=True)
