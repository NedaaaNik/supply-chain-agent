import os
import pandas as pd
from google.adk.agents import Agent

# --- 1. SETUP DATA ---
# We load the data globally so the tools can access it instantly.
# We use os.path to make sure it finds the CSV relative to this file.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, 'supply_chain.csv')

try:
    df = pd.read_csv(CSV_PATH)
    print(" Supply Chain Data Loaded Successfully")
except Exception as e:
    print(f" Error loading CSV: {e}")
    # Create an empty DF to prevent crash, but agent will fail to answer
    df = pd.DataFrame()

# --- 2. DEFINE TOOLS ---

def get_product_info(sku: str):
    """
    Retrieves full details for a specific product SKU.
    
    Args:
        sku: The unique Stock Keeping Unit ID (e.g., 'SKU0', 'SKU5').
    """
    # Clean whitespace to ensure matching works
    mask = df['SKU'].astype(str).str.strip() == sku.strip()
    product = df[mask]
    
    if product.empty:
        return f"Error: SKU '{sku}' not found in the database."
    return product.to_string(index=False)

def check_low_stock(threshold: int = 20):
    """
    Lists all products where stock levels are below a certain number.
    
    Args:
        threshold: The number to compare stock against (default is 20).
    """
    try:
        # Filter rows where Stock levels < threshold
        low_stock_items = df[df['Stock levels'] < int(threshold)]
        
        if low_stock_items.empty:
            return "All stock levels are healthy (above threshold)."
        
        # Return only relevant columns to keep context short
        return low_stock_items[['SKU', 'Product type', 'Stock levels', 'Lead times']].to_string(index=False)
    except Exception as e:
        return f"Error checking stock: {str(e)}"

def calculate_restock_needs(sku: str):
    """
    Calculates if a restock is needed based on stock, sales velocity, and lead time.
    
    Args:
        sku: The unique Stock Keeping Unit ID.
    """
    mask = df['SKU'].astype(str).str.strip() == sku.strip()
    product = df[mask]
    
    if product.empty:
        return "Error: SKU not found."
    
    try:
        stock = float(product['Stock levels'].values[0])
        lead_time = float(product['Lead times'].values[0])
        sales_per_month = float(product['Number of products sold'].values[0])
        
        # Estimate daily sales (simple average)
        daily_sales_est = sales_per_month / 30 
        safety_threshold = daily_sales_est * lead_time
        
        if stock < safety_threshold:
            return (f" ALERT: Restock needed for {sku}.\n"
                    f"Current Stock: {stock}\n"
                    f"Safety Threshold: {safety_threshold:.1f} (based on {lead_time} days lead time)\n"
                    f"Est. Daily Sales: {daily_sales_est:.1f}")
        else:
            return (f" Stock is healthy for {sku}.\n"
                    f"Current Stock: {stock}\n"
                    f"Safety Threshold: {safety_threshold:.1f}")
    except Exception as e:
        return f"Error calculating logic: {str(e)}"

# --- 3. DEFINE THE AGENT ---

root_agent = Agent(
    model="gemini-2.5-flash",  # Use a fast model good for tools
    name="supply_chain_agent",
    instruction="""
    You are an expert Supply Chain Assistant.
    You have access to a real-time inventory dataset via your tools.
    
    YOUR RULES:
    1. ALWAYS use the provided tools (get_product_info, check_low_stock, etc.) to look up data. Never guess.
    2. If the user asks about "Haircare" or general types, ask them for a specific SKU or list low stock items first.
    3. When you find a problem (like low stock), explain the math clearly to the user.
    """,
    tools=[get_product_info, check_low_stock, calculate_restock_needs]
)