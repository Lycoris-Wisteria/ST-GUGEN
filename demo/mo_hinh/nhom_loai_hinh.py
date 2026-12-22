"""Gom nhãn Yelp về 7 nhóm tiếng Việt dùng trên màn hình. Muốn đổi nhóm thì sửa bảng này."""
NHOM = [  # xét lần lượt, khớp nhóm nào trước thì lấy nhóm đó
    ("Cà phê & đồ ngọt", {"Coffee & Tea", "Cafes", "Bubble Tea", "Desserts", "Bakeries", "Ice Cream & Frozen Yogurt",
                          "Juice Bars & Smoothies", "Donuts", "Cupcakes", "Chocolatiers & Shops", "Shaved Ice",
                          "Coffee Roasteries", "Candy Stores", "Bagels"}),
    ("Bar & đêm", {"Nightlife", "Bars", "Breweries", "Wine Bars", "Pubs", "Cocktail Bars", "Sports Bars", "Lounges",
                   "Dance Clubs", "Gastropubs", "Wineries", "Distilleries", "Beer Bar", "Beer Gardens"}),
    ("Nhà hàng", {"Restaurants", "Food", "Food Trucks", "Sandwiches", "Pizza", "Seafood", "Specialty Food",
                  "Caterers", "Street Vendors", "Delis", "Farmers Market"}),
    ("Văn hoá & giải trí", {"Arts & Entertainment", "Museums", "Landmarks & Historical Buildings", "Art Galleries",
                            "Music Venues", "Performing Arts", "Cinema", "Zoos", "Aquariums", "Festivals",
                            "Botanical Gardens", "Stadiums & Arenas", "Art Museums", "Casinos"}),
    ("Ngoài trời", {"Active Life", "Parks", "Beaches", "Hiking", "Playgrounds", "Golf", "Amusement Parks",
                    "Swimming Pools", "Bowling", "Mini Golf", "Ski Resorts", "Dog Parks", "Rafting/Kayaking"}),
    ("Lưu trú & tham quan", {"Hotels & Travel", "Hotels", "Tours", "Venues & Event Spaces", "Train Stations",
                             "Airports", "Resorts", "Bed & Breakfast", "Transportation"}),
    ("Mua sắm", {"Shopping", "Shopping Centers", "Fashion", "Bookstores", "Department Stores", "Outlet Stores",
                 "Flowers & Gifts", "Grocery", "Books, Mags, Music & Video", "Antiques"}),
]
NGOAI = "Ngoài du lịch"


def nhom(nhan) -> str:
    s = set(nhan)
    for ten, bo in NHOM:
        if s & bo:
            return ten
    return NGOAI


def nhan_cu_the(nhan) -> str:
    """Nhãn chi tiết nhất Yelp ghi cho điểm này (nhãn sau thường hẹp hơn nhãn đầu)."""
    nhan = list(nhan)
    return nhan[-1] if nhan else ""
