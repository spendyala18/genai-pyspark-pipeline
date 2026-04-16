import logging
import sys
import numpy as np
import pandas as pd
from faker import Faker
from tqdm import tqdm
from typing import Optional
from pathlib import Path

# Ensure we can import from the project root
root_path = Path(__file__).resolve().parent.parent
if str(root_path) not in sys.path:
    sys.path.append(str(root_path))

try:
    from src.config import (
        CUSTOMERS_FILE, PRODUCTS_FILE, ORDERS_FILE,
        NUM_CUSTOMERS, NUM_PRODUCTS, NUM_ORDERS
    )
except ImportError:
    from config import (
        CUSTOMERS_FILE, PRODUCTS_FILE, ORDERS_FILE,
        NUM_CUSTOMERS, NUM_PRODUCTS, NUM_ORDERS
    )

class SyntheticDataGenerator:
    """
    A high-performance synthetic data generator for e-commerce testing.
    Uses statistical distributions to simulate realistic business data.
    """

    def __init__(self, seed: int = 42):
        """
        Initializes the generator with Faker and NumPy seeding.

        Args:
            seed (int): The random seed for reproducibility.
        """
        self.fake = Faker()
        Faker.seed(seed)
        np.random.seed(seed)
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(self.__class__.__name__)

    def generate_customers(self, n: int = 100000) -> pd.DataFrame:
        """
        Generates customer data with a normal distribution for age.

        Args:
            n (int): Number of customers to generate.

        Returns:
            pd.DataFrame: DataFrame containing customer profiles.
        """
        self.logger.info(f"Generating {n} customers...")
        
        # Normal distribution around 35 for age, clipped to realistic bounds
        ages = np.random.normal(loc=35, scale=12, size=n).astype(int)
        ages = np.clip(ages, 18, 90)
        
        customers = []
        for i in tqdm(range(n), desc="Processing Customers"):
            customers.append({
                "customer_id": i + 1,
                "name": self.fake.name(),
                "email": self.fake.email(),
                "age": int(ages[i]),
                "city": self.fake.city(),
                "country": self.fake.country(),
                "registration_date": self.fake.date_between(start_date="-3y", end_date="today")
            })
        return pd.DataFrame(customers)

    def generate_products(self, n: int = 10000) -> pd.DataFrame:
        """
        Generates product data with various categories and random stock levels.

        Args:
            n (int): Number of products to generate.

        Returns:
            pd.DataFrame: DataFrame containing product details.
        """
        self.logger.info(f"Generating {n} products...")
        categories = ['Electronics', 'Clothing', 'Home', 'Sports', 'Books']
        
        products = []
        for i in tqdm(range(n), desc="Processing Products"):
            products.append({
                "product_id": i + 1,
                "name": f"{self.fake.word().capitalize()} {self.fake.word()}",
                "category": np.random.choice(categories),
                "price": round(np.random.uniform(10, 500), 2),
                "stock": np.random.randint(0, 1001),
                "rating": round(np.random.uniform(1, 5), 1)
            })
        return pd.DataFrame(products)

    def generate_orders(self, n: int = 1000000, 
                        customers_df: Optional[pd.DataFrame] = None, 
                        products_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Generates order data using a Pareto distribution for customer loyalty (80/20 rule).

        Args:
            n (int): Total number of orders.
            customers_df: Source DataFrame for customer IDs.
            products_df: Source DataFrame for product IDs.

        Returns:
            pd.DataFrame: DataFrame containing order transactions.
        """
        if customers_df is None or products_df is None:
            raise ValueError("Customer and Product DataFrames are required to generate orders.")

        self.logger.info(f"Generating {n} orders with Pareto distribution...")
        
        # Simulate 80/20 rule: Pareto distribution with alpha ~1.16
        n_cust = len(customers_df)
        pareto_weights = np.random.pareto(1.16, n_cust) + 1
        probs = pareto_weights / np.sum(pareto_weights)
        
        # Sample IDs based on weights
        cust_ids = np.random.choice(customers_df['customer_id'], size=n, p=probs)
        prod_ids = np.random.choice(products_df['product_id'], size=n)
        quantities = np.random.randint(1, 11, size=n)
        
        orders = []
        for i in tqdm(range(n), desc="Assembling Orders"):
            orders.append({
                "order_id": i + 1,
                "customer_id": int(cust_ids[i]),
                "product_id": int(prod_ids[i]),
                "quantity": int(quantities[i]),
                "order_date": self.fake.date_between(start_date="-1y", end_date="today")
            })
        return pd.DataFrame(orders)

if __name__ == "__main__":
    gen = SyntheticDataGenerator()
    c_df = gen.generate_customers(NUM_CUSTOMERS)
    p_df = gen.generate_products(NUM_PRODUCTS)
    o_df = gen.generate_orders(NUM_ORDERS, c_df, p_df)
    
    # Save to disk
    c_df.to_csv(CUSTOMERS_FILE, index=False)
    p_df.to_csv(PRODUCTS_FILE, index=False)
    o_df.to_csv(ORDERS_FILE, index=False)
    logging.info("Successfully saved all datasets to data/raw/")