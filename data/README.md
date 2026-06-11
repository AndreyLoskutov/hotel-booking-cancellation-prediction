# Dataset Instructions

## Source

The dataset is publicly available on Kaggle:
[INN Hotels Group](https://www.kaggle.com/datasets/mariyamalshatta/inn-hotels-group)

The Kaggle data card lists the dataset license as **CC0: Public Domain**.

## Setup

1. Download `INNHotelsGroup.csv` from the link above.
2. Place it at:
   ```text
   data/raw/INNHotelsGroup.csv
   ```
3. Train the model:
   ```bash
   make train
   ```

The raw CSV is expected locally at `data/raw/INNHotelsGroup.csv`. Confirm the current Kaggle page before redistributing the raw data outside this project.

## Expected Columns

| Column | Type | Description |
|---|---|---|
| `Booking_ID` | str | Unique booking identifier, dropped before training |
| `no_of_adults` | int | Number of adults |
| `no_of_children` | int | Number of children |
| `no_of_weekend_nights` | int | Weekend nights booked |
| `no_of_week_nights` | int | Weekday nights booked |
| `type_of_meal_plan` | str | Meal plan type, categorical |
| `required_car_parking_space` | int | 1 if parking requested |
| `room_type_reserved` | str | Room type code, categorical |
| `lead_time` | int | Days between booking and arrival |
| `arrival_year` | int | Year of arrival |
| `arrival_month` | int | Month of arrival, 1-12 |
| `arrival_date` | int | Day of month of arrival |
| `market_segment_type` | str | Booking channel, such as Online, Offline, Corporate, Aviation, or Complementary |
| `repeated_guest` | int | 1 if returning guest |
| `no_of_previous_cancellations` | int | Prior cancellations by guest |
| `no_of_previous_bookings_not_canceled` | int | Prior non-cancelled bookings by guest |
| `avg_price_per_room` | float | Average room rate |
| `no_of_special_requests` | int | Number of special requests made |
| `booking_status` | str | Target: `Canceled` or `Not_Canceled` |

## Expected Shape

36,275 rows x 19 columns after loading.
