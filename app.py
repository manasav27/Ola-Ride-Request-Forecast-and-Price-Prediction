from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import pickle
import os
from geopy.geocoders import Nominatim
from geopy.distance import geodesic
import datetime
import json
from collections import defaultdict

app = Flask(__name__)

# Initialize variables
CSV_FILE = 'ride_data.csv'
MODEL_FILE = 'price_model.pkl'

# Load the model
try:
    with open(MODEL_FILE, 'rb') as f:
        model = pickle.load(f)
except FileNotFoundError:
    model = None
    print(f"Warning: {MODEL_FILE} not found. Price predictions will not be available.")

# Create CSV file if it doesn't exist
if not os.path.exists(CSV_FILE):
    df = pd.DataFrame(columns=['source', 'destination', 'distance', 'hour', 'day_of_week', 
                             'is_weekend', 'weather_condition', 'event_nearby', 'temperature', 
                             'ride_type', 'price', 'timestamp'])
    df.to_csv(CSV_FILE, index=False)

# Initialize geocoder
geolocator = Nominatim(user_agent="ride_price_predictor")

def estimate_distance(source, destination):
    try:
        # Clean up location strings
        source_query = source.strip()
        dest_query = destination.strip()
        
        # Add city name if not specified
        if 'hyderabad' not in source_query.lower():
            source_query = f"{source_query}, Hyderabad"
        if 'hyderabad' not in dest_query.lower():
            dest_query = f"{dest_query}, Hyderabad"
        
        # Get coordinates
        source_location = geolocator.geocode(source_query)
        dest_location = geolocator.geocode(dest_query)
        
        if source_location and dest_location:
            source_coords = (source_location.latitude, source_location.longitude)
            dest_coords = (dest_location.latitude, dest_location.longitude)
            
            # Calculate base distance
            base_distance = geodesic(source_coords, dest_coords).kilometers
            
            # Add compensation factor (3km) to match actual distance
            compensated_distance = base_distance + 3
            
            return compensated_distance, {
                'source_coords': {
                    'lat': source_location.latitude,
                    'lng': source_location.longitude,
                    'address': source_location.address
                },
                'destination_coords': {
                    'lat': dest_location.latitude,
                    'lng': dest_location.longitude,
                    'address': dest_location.address
                }
            }
    except Exception as e:
        print(f"Error in distance estimation: {str(e)}")
    return None, None

def calculate_price(distance, ride_type, hour, day_of_week, is_weekend, 
                   weather_condition, event_nearby, temperature):
    # Base price calculation
    base_price = 50  # Minimum fare
    price_per_km = 10 if ride_type == 'economy' else 15
    
    # Calculate base fare
    total_price = base_price + (distance * price_per_km)
    
    # Apply time-based multipliers
    if 7 <= hour <= 9 or 17 <= hour <= 19:  # Peak hours
        total_price *= 1.2
    elif 22 <= hour <= 5:  # Late night
        total_price *= 1.3
    
    # Weekend multiplier
    if is_weekend:
        total_price *= 1.15
    
    # Weather conditions
    if weather_condition == 'rainy':
        total_price *= 1.2
    elif weather_condition == 'foggy':
        total_price *= 1.1
    
    # Event nearby
    if event_nearby == 'yes':
        total_price *= 1.25
    
    # Temperature impact
    if temperature < 15 or temperature > 30:
        total_price *= 1.1
    
    return total_price, base_price, total_price / base_price

def count_similar_rides(source, destination, hour, day_of_week):
    try:
        df = pd.read_csv(CSV_FILE)
        similar_rides = df[
            (df['source'] == source) & 
            (df['destination'] == destination) &
            (df['hour'] == hour) &
            (df['day_of_week'] == day_of_week)
        ]
        return len(similar_rides)
    except Exception as e:
        print(f"Error counting similar rides: {str(e)}")
        return 0

def save_ride_data(source, destination, distance, hour, day_of_week, is_weekend,
                  weather_condition, event_nearby, temperature, ride_type, price):
    try:
        df = pd.read_csv(CSV_FILE)
        new_ride = pd.DataFrame([{
            'source': source,
            'destination': destination,
            'distance': distance,
            'hour': hour,
            'day_of_week': day_of_week,
            'is_weekend': is_weekend,
            'weather_condition': weather_condition,
            'event_nearby': event_nearby,
            'temperature': temperature,
            'ride_type': ride_type,
            'price': price,
            'timestamp': datetime.datetime.now().isoformat()
        }])
        df = pd.concat([df, new_ride], ignore_index=True)
        df.to_csv(CSV_FILE, index=False)
    except Exception as e:
        print(f"Error saving ride data: {str(e)}")

def get_price_trends(source, destination):
    try:
        df = pd.read_csv(CSV_FILE)
        similar_rides = df[
            (df['source'] == source) & 
            (df['destination'] == destination)
        ]
        
        if len(similar_rides) > 0:
            # Group by hour and calculate average price
            hourly_prices = similar_rides.groupby('hour')['price'].mean().reset_index()
            return {
                'labels': [f"{hour}:00" for hour in hourly_prices['hour']],
                'prices': hourly_prices['price'].tolist()
            }
    except Exception as e:
        print(f"Error getting price trends: {str(e)}")
    return {'labels': [], 'prices': []}

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        try:
            data = request.form
            
            # Get coordinates and distance
            distance, coords = estimate_distance(data['source'], data['destination'])
            if distance is None:
                return jsonify({'success': False, 'error': 'Could not estimate distance'})
            
            # Calculate price
            price, base_price, surge_multiplier = calculate_price(
                distance,
                data['ride_type'],
                int(data['hour']),
                int(data['day_of_week']),
                int(data['is_weekend']),
                data['weather_condition'],
                data['event_nearby'],
                float(data['temperature'])
            )
            
            # Count similar rides
            count = count_similar_rides(
                data['source'],
                data['destination'],
                int(data['hour']),
                int(data['day_of_week'])
            )
            
            # Save ride data
            save_ride_data(
                data['source'],
                data['destination'],
                distance,
                int(data['hour']),
                int(data['day_of_week']),
                int(data['is_weekend']),
                data['weather_condition'],
                data['event_nearby'],
                float(data['temperature']),
                data['ride_type'],
                price
            )
            
            # Get price trends
            trends = get_price_trends(data['source'], data['destination'])
            
            return jsonify({
                'success': True,
                'source': data['source'],
                'destination': data['destination'],
                'distance': round(distance, 2),
                'price': round(price, 2),
                'base_price': round(base_price, 2),
                'surge_multiplier': round(surge_multiplier, 2),
                'count': count,
                'source_coords': coords['source_coords'],
                'destination_coords': coords['destination_coords'],
                'trends': trends
            })
            
        except Exception as e:
            return jsonify({'success': False, 'error': str(e)})
    
    return render_template('index.html')

@app.route('/quick-estimate', methods=['POST'])
def quick_estimate():
    try:
        data = request.get_json()
        
        # Get coordinates and distance
        distance, coords = estimate_distance(data['source'], data['destination'])
        if distance is None:
            return jsonify({'success': False, 'error': 'Could not estimate distance'})
        
        # Use current time and default values for quick estimate
        now = datetime.datetime.now()
        price, base_price, surge_multiplier = calculate_price(
            distance,
            'economy',  # Default to economy
            now.hour,
            now.weekday(),
            1 if now.weekday() >= 5 else 0,
            'sunny',  # Default weather
            'no',  # Default event status
            25  # Default temperature
        )
        
        # Get price trends
        trends = get_price_trends(data['source'], data['destination'])
        
        return jsonify({
            'success': True,
            'source': data['source'],
            'destination': data['destination'],
            'distance': round(distance, 2),
            'price': round(price, 2),
            'base_price': round(base_price, 2),
            'surge_multiplier': round(surge_multiplier, 2),
            'count': count_similar_rides(data['source'], data['destination'], now.hour, now.weekday()),
            'source_coords': coords['source_coords'],
            'destination_coords': coords['destination_coords'],
            'trends': trends
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True) 