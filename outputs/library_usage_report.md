# Library Member Usage Analysis Report

**Prepared for:** College Library Management  
**Case Study:** 101 – Library Member Usage Groups with Selectable Linkage  

---

## 1. Purpose of the Analysis
The goal of this analysis is to help the library team understand how students and members use library services so that book purchasing, digital subscriptions, reading room seating, and reminder policies can be planned more effectively.

## 2. Dataset Description
We analysed records for **350 library members** across four monthly usage measures:
- **Books Borrowed Per Month**
- **Library Visits Per Month**
- **Late Returns**
- **E-Resource Hours** (time spent using online journals, e-books, and databases)

## 3. Grouping Methods Used
We used **Hierarchical Clustering** with three different rules (linkage methods) to group members into **3 usage groups**:
- **Ward Linkage:** Forms balanced, compact groups by keeping members in each group as similar as possible.
- **Complete Linkage:** Forms tight groups based on the farthest pair of members between two groups.
- **Average Linkage:** Balances group formation using the average distance between all pairs of members across groups.

## 4. Important Findings & Group Comparison
All three methods consistently identified three clear types of library users:

1. **Digital Resource Users (160 members across all three methods):**  
   Average **15.68 e-resource hours/month**, **1.84 books borrowed**, **3.48 visits**, and **0.49 late returns**. These members rely mainly on online resources rather than physical visits.
2. **Frequent Borrowers & Regular Visitors (107 members in Ward/Complete; 109 in Average):**  
   Average **~9.9 books borrowed**, **~14.1 visits/month**, **~6.3 e-resource hours**, and low late returns (**~1.1**). These are the most active physical library users.
3. **Members with Frequent Late Returns (83 members in Ward/Complete; 81 in Average):**  
   Average **~4.6 late returns/month**, with moderate borrowing (**~5.5 books**) and visits (**~6.5 visits**).

### Cluster Size Comparison (350 Total Members)
| Linkage Method | Group A (Digital Users) | Group B (Frequent Borrowers) | Group C (Frequent Late Returns) |
| :--- | :---: | :---: | :---: |
| **Ward** | 160 | 107 | 83 |
| **Complete** | 160 | 107 | 83 |
| **Average** | 160 | 109 | 81 |

*Note:* Changing the linkage method changes how borderline members are assigned. For example, Average linkage placed 2 borderline members into the Frequent Borrowers group instead of the Frequent Late Returns group.

## 5. Practical Recommendations for Library Management
1. **Expand E-Resource Access:** Nearly half of the members (160 out of 350) are primarily digital users. Invest in more e-journals, remote login support, and online orientation sessions.
2. **Support Frequent Borrowers:** Increase copies of high-demand textbooks and reserve quiet study seating for the ~107–109 regular physical visitors.
3. **Reduce Late Returns:** Send automated SMS/email due-date reminders 2 days before the deadline to the ~81–83 members who frequently return books late, and offer an easy online renewal option.
