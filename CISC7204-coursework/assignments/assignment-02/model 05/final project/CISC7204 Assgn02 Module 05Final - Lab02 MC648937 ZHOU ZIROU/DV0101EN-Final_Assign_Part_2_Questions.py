#!/usr/bin/env python
# coding: utf-8
import dash
from dash import html, dcc, Input, Output
import plotly.express as px
import pandas as pd

app = dash.Dash(__name__)

df = pd.read_csv('https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBMDeveloperSkillsNetwork-DV0101EN-SkillsNetwork/Data%20Files/historical_automobile_sales.csv')

dropdown_options = [
    {'label': 'Yearly Statistics', 'value': 'Yearly Statistics'},
    {'label': 'Recession Period Statistics', 'value': 'Recession Period Statistics'}
]
year_list = [i for i in range(1980, 2024, 1)]

app.layout = html.Div([
    html.H1(
        "Automobile Sales Statistics Dashboard",
        style={
            'textAlign': 'center',
            'color': '#503D36',
            'font-size': 24
        }
    ),
    html.Div([
        html.Label("Select Statistics:"),
        dcc.Dropdown(
            id='dropdown-statistics',
            options=dropdown_options,
            value='Select Statistics',
            placeholder='Select a report type',
            style={'width':'80%', 'padding':'3px', 'font-size':20, 'textAlign':'center'}
        )
    ]),
    html.Div([
        dcc.Dropdown(
            id='select-year',
            options=[{'label':i, 'value':i} for i in year_list],
            value='Select-year',
            placeholder='Select-year'
        )
    ]),
    html.Div([
        html.Div(
            id='output-container',
            className='chart-grid',
            style={'display': 'flex'}
        )
    ])
])

@app.callback(
    Output('select-year', 'disabled'),
    Input('dropdown-statistics', 'value')
)
def update_input_container(selected_stat):
    if selected_stat == 'Yearly Statistics':
        return False
    else:
        return True

@app.callback(
    Output('output-container', 'children'),
    [Input('dropdown-statistics','value'), Input('select-year','value')]
)
def update_output_container(selected_stat, input_year):
    if selected_stat == 'Recession Period Statistics':
        recession_data = df[df['Recession'] == 1]

        yearly_rec = recession_data.groupby('Year')['Automobile_Sales'].mean().reset_index()
        R_chart1 = dcc.Graph(
            figure=px.line(yearly_rec,
                x='Year',
                y='Automobile_Sales',
                title="汽车销量在衰退期内（按年计）波动"))

        average_sales = recession_data.groupby('Vehicle_Type')['Automobile_Sales'].mean().reset_index()
        R_chart2 = dcc.Graph(
            figure=px.bar(average_sales,
                x='Vehicle_Type',
                y='Automobile_Sales',
                title="按车辆类型的平均销量"))

        exp_rec = recession_data.groupby('Vehicle_Type')['Advertising_Expenditure'].sum().reset_index()
        R_chart3 = dcc.Graph(
            figure=px.pie(exp_rec,
                values='Advertising_Expenditure',
                names='Vehicle_Type',
                title="经济衰退期间按车辆类型划分总支出份额"))

        unemp_data = recession_data.groupby(['unemployment_rate','Vehicle_Type'])['Automobile_Sales'].mean().reset_index()
        R_chart4 = dcc.Graph(
            figure=px.bar(unemp_data,
                x='unemployment_rate',
                y='Automobile_Sales',
                color='Vehicle_Type',
                labels={'unemployment_rate': '失业率', 'Automobile_Sales': '平均汽车销量'},
                title='失业率对车辆类型和销量的影响'))

        return [
            html.Div(className='chart-item', children=[html.Div(children=R_chart1),html.Div(children=R_chart2)],style={'display':'flex'}),
            html.Div(className='chart-item', children=[html.Div(children=R_chart3),html.Div(children=R_chart4)],style={'display':'flex'})
            ]
    elif (input_year and selected_stat == 'Yearly Statistics'):
        yearly_data = df[df['Year'] == input_year]

        Y_chart1 = dcc.Graph(figure=px.line(yearly_data, x='Month',y='Automobile_Sales',title="年度汽车销量按月"))
        Y_chart2 = dcc.Graph(figure=px.bar(yearly_data,x='Vehicle_Type',y='Automobile_Sales',title="当年各车型销量"))
        Y_chart3 = dcc.Graph(figure=px.pie(yearly_data,values='Advertising_Expenditure',names='Vehicle_Type',title="当年广告支出占比"))
        Y_chart4 = dcc.Graph(figure=px.bar(yearly_data,x='unemployment_rate',y='Automobile_Sales',color='Vehicle_Type',title="当年失业率与销量"))

        return [
            html.Div(className='chart-item', children=[html.Div(Y_chart1),html.Div(Y_chart2)],style={'display':'flex'}),
            html.Div(className='chart-item', children=[html.Div(Y_chart3),html.Div(Y_chart4)],style={'display':'flex'})
        ]
    else:
        return None

if __name__ == '__main__':
    app.run(debug=True, port=8051)