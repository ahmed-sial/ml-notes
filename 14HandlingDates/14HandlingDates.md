# Handling Date and Time

```python
import numpy as np
import pandas as pd


# Converting to datetime datatype
date['date'] = pd.to_datetime(date['date'])

# Extract year
date['date_year'] = date['date'].dt.year

# Extract month 
date['date_month_no'] = date['date'].dt.month

# Extract month name 
date['date_month_name'] = date['date'].dt.month_name()

# Extract day
date['date_day'] = date['date'].dt.day

# Extract day of week
date['date_dow'] = date['date'].dt.dayofweek

# Extract day of week - name
date['date_dow_name'] = date['date'].dt.day_name()

# Is weekend?
date['date_is_weekend'] = np.where(date['date_dow_name'].isin(['Sunday', 'Saturday']), 1,0)

# Extract week
date['date_week'] = date['date'].dt.week

# Extract quarter
date['quarter'] = date['date'].dt.quarter

# Extract semester
date['semester'] = np.where(date['quarter'].isin([1,2]), 1, 2)

import datetime
today = datetime.datetime.today()
today - date['date']
(today - date['date']).dt.days

# Months passed
np.round((today -date['date']) / np.timedelta64(1, 'M'),0)

# Converting to datetime datatype
time['date'] = pd.to_datetime(time['date'])
time['hour'] = time['date'].dt.hour
time['min'] = time['date'].dt.minute
time['sec'] = time['date'].dt.second
time['time'] = time['date'].dt.time
today - time['date']

# In seconds
(today - time['date'])/np.timedelta64(1,'s')

# In minutes
(today - time['date'])/np.timedelta64(1,'m')

# In hours
(today - time['date'])/np.timedelta64(1,'h')
```